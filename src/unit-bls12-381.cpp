#include "unit-bls12-381.hpp"

#include "sha256.hpp"
#include "unit-parallel.hpp"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstring>
#include <exception>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <system_error>
#include <thread>
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(VERILORA_DISABLE_ADX)
#include <cpuid.h>
#include <immintrin.h>
#define VL_X86_ADX 1
#endif

namespace verilora_unit {
namespace {

using u64 = std::uint64_t;
using u128 = unsigned __int128;
using U256 = std::array<u64, 4>;
using U384 = std::array<u64, 6>;

// BLS12-381 scalar field Fr constants (little-endian 64-bit limbs).
constexpr U256 kFrMod = {{
    0xffffffff00000001ULL, 0x53bda402fffe5bfeULL,
    0x3339d80809a1d805ULL, 0x73eda753299d7d48ULL}};
constexpr u64 kFrInv64 = 0xfffffffeffffffffULL;
constexpr U256 kFrR = {{
    0x00000001fffffffeULL, 0x5884b7fa00034802ULL,
    0x998c4fefecbc4ff5ULL, 0x1824b159acc5056fULL}};
constexpr U256 kFrR2 = {{
    0xc999e990f3f29c6dULL, 0x2b6cedcb87925c23ULL,
    0x05d314967254398fULL, 0x0748d9d99f59ff11ULL}};
constexpr U256 kFrB128Mont = {{
    0xcf2ab21bf81f712dULL, 0x9277efb8ac0a600dULL,
    0x7abbe5687369510aULL, 0x2dbeaf1fd4843acbULL}};
constexpr U256 kFrExpRMinus2 = {{
    0xfffffffeffffffffULL, 0x53bda402fffe5bfeULL,
    0x3339d80809a1d805ULL, 0x73eda753299d7d48ULL}};

// BLS12-381 base field Fp constants (little-endian 64-bit limbs).
constexpr U384 kFpMod = {{
    0xb9feffffffffaaabULL, 0x1eabfffeb153ffffULL,
    0x6730d2a0f6b0f624ULL, 0x64774b84f38512bfULL,
    0x4b1ba7b6434bacd7ULL, 0x1a0111ea397fe69aULL}};
constexpr u64 kFpInv64 = 0x89f3fffcfffcfffdULL;
constexpr U384 kFpR = {{
    0x760900000002fffdULL, 0xebf4000bc40c0002ULL,
    0x5f48985753c758baULL, 0x77ce585370525745ULL,
    0x5c071a97a256ec6dULL, 0x15f65ec3fa80e493ULL}};
constexpr U384 kFpR2 = {{
    0xf4df1f341c341746ULL, 0x0a76e6a609d104f1ULL,
    0x8de5476c4c95b6d5ULL, 0x67eb88a9939d83c0ULL,
    0x9a793e85b519952dULL, 0x11988fe592cae3aaULL}};
constexpr U384 kFpB128Mont = {{
    0x967d3988a62b6c9dULL, 0x4532383fa8eaff4eULL,
    0x8238308703310846ULL, 0x15efebb5d396d7cfULL,
    0xfab7cd07ee4e16bcULL, 0x02cb5d3a884e56c4ULL}};
constexpr U384 kFpFourMont = {{
    0xaa270000000cfff3ULL, 0x53cc0032fc34000aULL,
    0x478fe97a6b0a807fULL, 0xb1d37ebee6ba24d7ULL,
    0x8ec9733bbf78ab2fULL, 0x09d645513d83de7eULL}};
constexpr U384 kFpBetaEndoMont = {{
    0x30f1361b798a64e8ULL, 0xf3b8ddab7ece5a2aULL,
    0x16a8ca3ac61577f7ULL, 0xc26a2ff874fd029bULL,
    0x3636b76660701c6eULL, 0x051ba4ab241b6160ULL}};
constexpr U384 kFpSqrtExp = {{
    0xee7fbfffffffeaabULL, 0x07aaffffac54ffffULL,
    0xd9cc34a83dac3d89ULL, 0xd91dd2e13ce144afULL,
    0x92c6e9ed90d2eb35ULL, 0x0680447a8e5ff9a6ULL}};
constexpr U384 kFpExpPMinus2 = {{
    0xb9feffffffffaaa9ULL, 0x1eabfffeb153ffffULL,
    0x6730d2a0f6b0f624ULL, 0x64774b84f38512bfULL,
    0x4b1ba7b6434bacd7ULL, 0x1a0111ea397fe69aULL}};

// Cofactor h1 = 0x396c8c005555e1568c00aaab0000aaab and |x0| = 0xd201000000010000.
constexpr std::array<u64, 2> kCofactorH1 = {{
    0x8c00aaab0000aaabULL, 0x396c8c005555e156ULL}};
constexpr u64 kAbsX0 = 0xd201000000010000ULL;

// Standard BLS12-381 G1 generator (standard integer Fp limbs).
constexpr U384 kG1GenX = {{
    0xfb3af00adb22c6bbULL, 0x6c55e83ff97a1aefULL,
    0xa14e3a3f171bac58ULL, 0xc3688c4f9774b905ULL,
    0x2695638c4fa9ac0fULL, 0x17f1d3a73197d794ULL}};
constexpr U384 kG1GenY = {{
    0x0caa232946c5e7e1ULL, 0xd03cc744a2888ae4ULL,
    0x00db18cb2c04b3edULL, 0xfcf5e095d5d00af6ULL,
    0xa09e30ed741d8ae4ULL, 0x08b3f481e3aaa0f1ULL}};

template <std::size_t N>
inline bool limbs_is_zero(const std::array<u64, N>& a) noexcept {
    u64 acc = 0;
    for (std::size_t i = 0; i < N; ++i) acc |= a[i];
    return acc == 0;
}

template <std::size_t N>
inline bool limbs_gte(const std::array<u64, N>& a,
                      const std::array<u64, N>& b) noexcept {
    for (std::size_t i = N; i > 0; --i) {
        if (a[i - 1] != b[i - 1]) return a[i - 1] > b[i - 1];
    }
    return true;
}

template <std::size_t N>
inline bool limbs_lt(const std::array<u64, N>& a,
                     const std::array<u64, N>& b) noexcept {
    return !limbs_gte(a, b);
}

template <std::size_t N>
inline std::array<u64, N> limbs_sub_raw(const std::array<u64, N>& a,
                                        const std::array<u64, N>& b,
                                        u64& borrow_out) noexcept {
    std::array<u64, N> out{};
#if defined(VL_X86_ADX)
    unsigned char borrow = 0;
    for (std::size_t i = 0; i < N; ++i) {
        unsigned long long limb;
        borrow = _subborrow_u64(borrow, a[i], b[i], &limb);
        out[i] = limb;
    }
    borrow_out = borrow;
#else
    u64 borrow = 0;
    for (std::size_t i = 0; i < N; ++i) {
        const u128 diff = static_cast<u128>(a[i]) - b[i] - borrow;
        out[i] = static_cast<u64>(diff);
        borrow = static_cast<u64>(diff >> 127);
    }
    borrow_out = borrow;
#endif
    return out;
}

template <std::size_t N>
inline std::array<u64, N> field_add(const std::array<u64, N>& a,
                                    const std::array<u64, N>& b,
                                    const std::array<u64, N>& mod) noexcept {
    std::array<u64, N> sum{};
#if defined(VL_X86_ADX)
    unsigned char carry = 0;
    for (std::size_t i = 0; i < N; ++i) {
        unsigned long long limb;
        carry = _addcarry_u64(carry, a[i], b[i], &limb);
        sum[i] = limb;
    }
#else
    u64 carry = 0;
    for (std::size_t i = 0; i < N; ++i) {
        const u128 t = static_cast<u128>(a[i]) + b[i] + carry;
        sum[i] = static_cast<u64>(t);
        carry = static_cast<u64>(t >> 64);
    }
#endif
    if (carry || limbs_gte(sum, mod)) {
        u64 borrow = 0;
        sum = limbs_sub_raw(sum, mod, borrow);
    }
    return sum;
}

template <std::size_t N>
inline std::array<u64, N> field_sub(const std::array<u64, N>& a,
                                    const std::array<u64, N>& b,
                                    const std::array<u64, N>& mod) noexcept {
    u64 borrow = 0;
    std::array<u64, N> diff = limbs_sub_raw(a, b, borrow);
    if (borrow) {
#if defined(VL_X86_ADX)
        unsigned char carry = 0;
        for (std::size_t i = 0; i < N; ++i) {
            unsigned long long limb;
            carry = _addcarry_u64(carry, diff[i], mod[i], &limb);
            diff[i] = limb;
        }
#else
        u64 carry = 0;
        for (std::size_t i = 0; i < N; ++i) {
            const u128 t = static_cast<u128>(diff[i]) + mod[i] + carry;
            diff[i] = static_cast<u64>(t);
            carry = static_cast<u64>(t >> 64);
        }
#endif
    }
    return diff;
}

template <std::size_t N>
inline std::array<u64, N> field_neg(const std::array<u64, N>& a,
                                    const std::array<u64, N>& mod) noexcept {
    if (limbs_is_zero(a)) return a;
    u64 borrow = 0;
    return limbs_sub_raw(mod, a, borrow);
}

// CIOS Montgomery multiplication: returns (a * b * R^{-1}) mod m where R = 2^{64*N}.
template <std::size_t N>
inline std::array<u64, N> mont_mul(const std::array<u64, N>& a,
                                   const std::array<u64, N>& b,
                                   const std::array<u64, N>& mod,
                                   u64 inv64) noexcept {
    std::array<u64, N + 2> t{};
    for (std::size_t i = 0; i < N; ++i) {
        u64 carry = 0;
        const u128 bi = static_cast<u128>(b[i]);
        for (std::size_t j = 0; j < N; ++j) {
            const u128 prod = static_cast<u128>(a[j]) * bi + t[j] + carry;
            t[j] = static_cast<u64>(prod);
            carry = static_cast<u64>(prod >> 64);
        }
        const u128 hi = static_cast<u128>(t[N]) + carry;
        t[N] = static_cast<u64>(hi);
        t[N + 1] = static_cast<u64>(hi >> 64);

        const u64 m = t[0] * inv64;
        const u128 m0 = static_cast<u128>(m) * mod[0] + t[0];
        carry = static_cast<u64>(m0 >> 64);
        for (std::size_t j = 1; j < N; ++j) {
            const u128 prod = static_cast<u128>(m) * mod[j] + t[j] + carry;
            t[j - 1] = static_cast<u64>(prod);
            carry = static_cast<u64>(prod >> 64);
        }
        const u128 hi2 = static_cast<u128>(t[N]) + carry;
        t[N - 1] = static_cast<u64>(hi2);
        t[N] = t[N + 1] + static_cast<u64>(hi2 >> 64);
    }

    std::array<u64, N> res{};
    for (std::size_t i = 0; i < N; ++i) res[i] = t[i];
    if (t[N] || limbs_gte(res, mod)) {
        u64 borrow = 0;
        res = limbs_sub_raw(res, mod, borrow);
    }
    return res;
}

#if defined(VL_X86_ADX)
// Two independent carry chains for the inner loops of the same CIOS REDC.
// mulx leaves CF/OF untouched. adcx accumulates low halves, adox high
// halves one limb up. With inputs < p and p < R/2, each outer iteration
// ends below 2p. The final limb holds both carries without overflow.
inline bool has_adx() noexcept {
    static const bool supported = [] {
        unsigned a, b, c, d;
        return __get_cpuid_count(7, 0, &a, &b, &c, &d) && (b & bit_BMI2) && (b & bit_ADX);
    }();
    return supported;
}

#define VL_PRODUCT(base, offset, x, y) \
    "mulxq " #offset "(%[" #base "]), %[lo], %[hi]\n\t" \
    "adcxq %[lo], %[" #x "]\n\t" \
    "adoxq %[hi], %[" #y "]\n\t"
#define VL_ROW6(base, q0, q1, q2, q3, q4, q5, q6) \
    VL_PRODUCT(base, 0, q0, q1) \
    VL_PRODUCT(base, 8, q1, q2) \
    VL_PRODUCT(base, 16, q2, q3) \
    VL_PRODUCT(base, 24, q3, q4) \
    VL_PRODUCT(base, 32, q4, q5) \
    VL_PRODUCT(base, 40, q5, q6) \
    "adcxq %[z], %[" #q6 "]\n\t" \
    "adoxq %[z], %[" #q6 "]\n\t"
#define VL_ROW4(base, q0, q1, q2, q3, q4) \
    VL_PRODUCT(base, 0, q0, q1) \
    VL_PRODUCT(base, 8, q1, q2) \
    VL_PRODUCT(base, 16, q2, q3) \
    VL_PRODUCT(base, 24, q3, q4) \
    "adcxq %[z], %[" #q4 "]\n\t" \
    "adoxq %[z], %[" #q4 "]\n\t"
#define VL_STEP(row, offset, first, last, ...) \
    "movq " #offset "(%[bp]), %%rdx\n\t" \
    "xorq %[" #last "], %[" #last "]\n\t" \
    row(ap, __VA_ARGS__) \
    "movq %[" #first "], %%rdx\n\t" \
    "imulq %[inv], %%rdx\n\t" \
    "xorl %k[z], %k[z]\n\t" \
    row(mp, __VA_ARGS__)

__attribute__((noinline)) U384 fp_mont_mul_adx(const U384& a, const U384& b) noexcept {
    u64 v0 = 0, v1 = 0, v2 = 0, v3 = 0, v4 = 0, v5 = 0, v6, lo, hi, z, digit;
    // Each step zeros the low limb. Rotate register names to divide by 2^64.
    __asm__(
        "xorl %k[z], %k[z]\n\t"
        VL_STEP(VL_ROW6,  0, v0, v6, v0, v1, v2, v3, v4, v5, v6)
        VL_STEP(VL_ROW6,  8, v1, v0, v1, v2, v3, v4, v5, v6, v0)
        VL_STEP(VL_ROW6, 16, v2, v1, v2, v3, v4, v5, v6, v0, v1)
        VL_STEP(VL_ROW6, 24, v3, v2, v3, v4, v5, v6, v0, v1, v2)
        VL_STEP(VL_ROW6, 32, v4, v3, v4, v5, v6, v0, v1, v2, v3)
        VL_STEP(VL_ROW6, 40, v5, v4, v5, v6, v0, v1, v2, v3, v4)
        : [v0] "+&r"(v0), [v1] "+&r"(v1), [v2] "+&r"(v2), [v3] "+&r"(v3),
          [v4] "+&r"(v4), [v5] "+&r"(v5), [v6] "=&r"(v6), [z] "=&r"(z),
          [lo] "=&r"(lo), [hi] "=&r"(hi), "=&d"(digit)
        : [ap] "r"(a.data()), [bp] "r"(b.data()), [mp] "r"(kFpMod.data()),
          [inv] "m"(kFpInv64)
        : "cc", "memory");
    U384 out{{v6, v0, v1, v2, v3, v4}};
    if (limbs_gte(out, kFpMod)) {
        u64 borrow = 0;
        out = limbs_sub_raw(out, kFpMod, borrow);
    }
    return out;
}

__attribute__((noinline)) U256 fr_mont_mul_adx(const U256& a, const U256& b) noexcept {
    u64 v0 = 0, v1 = 0, v2 = 0, v3 = 0, v4, lo, hi, z, digit;
    // Each step zeros the low limb. Rotate register names to divide by 2^64.
    __asm__(
        "xorl %k[z], %k[z]\n\t"
        VL_STEP(VL_ROW4,  0, v0, v4, v0, v1, v2, v3, v4)
        VL_STEP(VL_ROW4,  8, v1, v0, v1, v2, v3, v4, v0)
        VL_STEP(VL_ROW4, 16, v2, v1, v2, v3, v4, v0, v1)
        VL_STEP(VL_ROW4, 24, v3, v2, v3, v4, v0, v1, v2)
        : [v0] "+&r"(v0), [v1] "+&r"(v1), [v2] "+&r"(v2), [v3] "+&r"(v3),
          [v4] "=&r"(v4), [z] "=&r"(z),
          [lo] "=&r"(lo), [hi] "=&r"(hi), "=&d"(digit)
        : [ap] "r"(a.data()), [bp] "r"(b.data()), [mp] "r"(kFrMod.data()),
          [inv] "m"(kFrInv64)
        : "cc", "memory");
    U256 out{{v4, v0, v1, v2}};
    if (limbs_gte(out, kFrMod)) {
        u64 borrow = 0;
        out = limbs_sub_raw(out, kFrMod, borrow);
    }
    return out;
}

#undef VL_STEP
#undef VL_ROW4
#undef VL_ROW6
#undef VL_PRODUCT
#endif

inline U256 fr_mont_mul(const U256& a, const U256& b) noexcept {
#if defined(VL_X86_ADX)
    if (has_adx()) return fr_mont_mul_adx(a, b);
#endif
    return mont_mul(a, b, kFrMod, kFrInv64);
}

template <std::size_t N>
inline std::array<u64, N> mont_pow(std::array<u64, N> base_mont,
                                   const std::array<u64, N>& exp,
                                   const std::array<u64, N>& one_mont,
                                   const std::array<u64, N>& mod,
                                   u64 inv64) noexcept {
    std::array<u64, N> acc = one_mont;
    for (std::size_t limb = 0; limb < N; ++limb) {
        u64 w = exp[limb];
        for (unsigned bit = 0; bit < 64; ++bit) {
            if (w & 1ULL) acc = mont_mul(acc, base_mont, mod, inv64);
            base_mont = mont_mul(base_mont, base_mont, mod, inv64);
            w >>= 1;
        }
    }
    return acc;
}

inline U256 fr_to_u256(const UnitFr& a) noexcept {
    U256 out{};
    for (std::size_t i = 0; i < 4; ++i) {
        out[i] = static_cast<u64>(a.limbs[2 * i]) |
                 (static_cast<u64>(a.limbs[2 * i + 1]) << 32);
    }
    return out;
}

inline UnitFr u256_to_fr(const U256& a) noexcept {
    UnitFr out{};
    for (std::size_t i = 0; i < 4; ++i) {
        out.limbs[2 * i] = static_cast<std::uint32_t>(a[i] & 0xffffffffULL);
        out.limbs[2 * i + 1] = static_cast<std::uint32_t>(a[i] >> 32);
    }
    return out;
}

inline U384 fp_to_u384(const UnitFp& a) noexcept {
    U384 out{};
    for (std::size_t i = 0; i < 6; ++i) {
        out[i] = static_cast<u64>(a.limbs[2 * i]) |
                 (static_cast<u64>(a.limbs[2 * i + 1]) << 32);
    }
    return out;
}

inline UnitFp u384_to_fp(const U384& a) noexcept {
    UnitFp out{};
    for (std::size_t i = 0; i < 6; ++i) {
        out.limbs[2 * i] = static_cast<std::uint32_t>(a[i] & 0xffffffffULL);
        out.limbs[2 * i + 1] = static_cast<std::uint32_t>(a[i] >> 32);
    }
    return out;
}

inline U256 fr_to_mont(const U256& a) noexcept {
    return fr_mont_mul(a, kFrR2);
}

inline U256 fr_from_mont(const U256& a) noexcept {
    constexpr U256 kOne = {{1ULL, 0ULL, 0ULL, 0ULL}};
    return fr_mont_mul(a, kOne);
}

inline U384 fp_to_mont(const U384& a) noexcept {
    return mont_mul(a, kFpR2, kFpMod, kFpInv64);
}

inline U384 fp_from_mont(const U384& a) noexcept {
    constexpr U384 kOne = {{1ULL, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL}};
    return mont_mul(a, kOne, kFpMod, kFpInv64);
}

inline U384 fp_mont_add(const U384& a, const U384& b) noexcept {
    return field_add(a, b, kFpMod);
}

inline U384 fp_mont_sub(const U384& a, const U384& b) noexcept {
    return field_sub(a, b, kFpMod);
}

inline U384 fp_mont_neg(const U384& a) noexcept {
    return field_neg(a, kFpMod);
}


inline U384 fp_mont_mul(const U384& a, const U384& b) noexcept {
#if defined(VL_X86_ADX)
    if (has_adx()) return fp_mont_mul_adx(a, b);
#endif
    return mont_mul(a, b, kFpMod, kFpInv64);
}

// Specialized 6-limb BLS12-381 Fp Montgomery squaring (21 + 36 = 57 muls vs 72 in mont_mul).
inline U384 fp_mont_sqr(const U384& a) noexcept {
#if defined(VL_X86_ADX)
    if (has_adx()) return fp_mont_mul_adx(a, a);
#endif
    u64 r[12] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};

    // 1. Off-diagonal products a[i] * a[j] for 0 <= i < j < 6 (15 muls).
    for (std::size_t i = 0; i < 5; ++i) {
        u64 carry = 0;
        const u128 ai = static_cast<u128>(a[i]);
        for (std::size_t j = i + 1; j < 6; ++j) {
            const u128 prod = ai * a[j] + r[i + j] + carry;
            r[i + j] = static_cast<u64>(prod);
            carry = static_cast<u64>(prod >> 64);
        }
        r[i + 6] = carry;
    }

    // 2. Double off-diagonal terms.
    r[11] = r[10] >> 63;
    for (std::size_t k = 10; k >= 2; --k) {
        r[k] = (r[k] << 1) | (r[k - 1] >> 63);
    }
    r[1] <<= 1;

    // 3. Add diagonal squares a[i]^2 (6 muls).
    {
        u64 carry = 0;
        for (std::size_t i = 0; i < 6; ++i) {
            const u128 sq = static_cast<u128>(a[i]) * a[i] + r[2 * i] + carry;
            r[2 * i] = static_cast<u64>(sq);
            const u128 hi = static_cast<u128>(r[2 * i + 1]) + static_cast<u64>(sq >> 64);
            r[2 * i + 1] = static_cast<u64>(hi);
            carry = static_cast<u64>(hi >> 64);
        }
    }

    // 4. Montgomery reduction mod kFpMod (36 muls).
    u64 carry2 = 0;
    for (std::size_t i = 0; i < 6; ++i) {
        const u64 m = r[i] * kFpInv64;
        const u128 m0 = static_cast<u128>(m) * kFpMod[0] + r[i];
        u64 carry = static_cast<u64>(m0 >> 64);
        for (std::size_t j = 1; j < 6; ++j) {
            const u128 prod = static_cast<u128>(m) * kFpMod[j] + r[i + j] + carry;
            r[i + j] = static_cast<u64>(prod);
            carry = static_cast<u64>(prod >> 64);
        }
        const u128 s = static_cast<u128>(r[i + 6]) + carry + carry2;
        r[i + 6] = static_cast<u64>(s);
        carry2 = static_cast<u64>(s >> 64);
    }

    U384 res{{r[6], r[7], r[8], r[9], r[10], r[11]}};
    if (carry2 || limbs_gte(res, kFpMod)) {
        u64 borrow = 0;
        res = limbs_sub_raw(res, kFpMod, borrow);
    }
    return res;
}

inline U384 fp_mont_double(const U384& a) noexcept {
    return field_add(a, a, kFpMod);
}

// 4-bit fixed-window Fermat inversion a^(p-2) mod p (uses fast fp_mont_sqr + ~95 muls).
inline U384 fp_mont_inv(const U384& a) noexcept {
    if (limbs_is_zero(a)) return a;
    U384 tbl[16];
    tbl[0] = kFpR;
    tbl[1] = a;
    for (int i = 2; i < 16; ++i) {
        tbl[i] = (i & 1) ? fp_mont_mul(tbl[i - 1], a) : fp_mont_sqr(tbl[i >> 1]);
    }
    U384 acc = kFpR;
    bool started = false;
    for (int limb = 5; limb >= 0; --limb) {
        const u64 w = kFpExpPMinus2[limb];
        for (int shift = 60; shift >= 0; shift -= 4) {
            const unsigned nib = static_cast<unsigned>((w >> shift) & 0xFULL);
            if (!started) {
                if (nib != 0U) {
                    acc = tbl[nib];
                    started = true;
                }
            } else {
                acc = fp_mont_sqr(acc);
                acc = fp_mont_sqr(acc);
                acc = fp_mont_sqr(acc);
                acc = fp_mont_sqr(acc);
                if (nib != 0U) acc = fp_mont_mul(acc, tbl[nib]);
            }
        }
    }
    return acc;
}

// Internal Montgomery-coordinate Jacobian G1 point (for fast curve arithmetic).
struct JacMont {
    U384 x{};
    U384 y{};
    U384 z{};
};

inline bool jac_is_inf(const JacMont& p) noexcept {
    return limbs_is_zero(p.z);
}

inline JacMont jac_inf() noexcept {
    return JacMont{};
}

inline JacMont affine_to_jac(const UnitG1Affine& p) noexcept {
    if (p.infinity) return jac_inf();
    return JacMont{fp_to_mont(fp_to_u384(p.x)),
                   fp_to_mont(fp_to_u384(p.y)),
                   kFpR};
}

inline UnitG1Affine jac_to_affine(const JacMont& p) noexcept {
    if (jac_is_inf(p)) return g1_infinity();
    const U384 z_inv = fp_mont_inv(p.z);
    const U384 z_inv2 = fp_mont_sqr(z_inv);
    const U384 z_inv3 = fp_mont_mul(z_inv2, z_inv);
    UnitG1Affine out{};
    out.x = u384_to_fp(fp_from_mont(fp_mont_mul(p.x, z_inv2)));
    out.y = u384_to_fp(fp_from_mont(fp_mont_mul(p.y, z_inv3)));
    out.infinity = false;
    return out;
}

inline JacMont jac_neg(const JacMont& p) noexcept {
    if (jac_is_inf(p)) return p;
    return JacMont{p.x, fp_mont_neg(p.y), p.z};
}

// Short Weierstrass a = 0 Jacobian doubling (dbl-2009-l).
inline JacMont jac_double(const JacMont& p) noexcept {
    if (jac_is_inf(p) || limbs_is_zero(p.y)) return jac_inf();
    const U384 a = fp_mont_sqr(p.x);
    const U384 b = fp_mont_sqr(p.y);
    U384 c = fp_mont_sqr(b);
    const U384 d = fp_mont_double(fp_mont_double(fp_mont_mul(p.x, b)));
    const U384 e = fp_mont_add(fp_mont_double(a), a);
    const U384 f = fp_mont_sqr(e);
    JacMont out{};
    out.x = fp_mont_sub(fp_mont_sub(f, d), d);
    c = fp_mont_double(fp_mont_double(fp_mont_double(c)));
    out.y = fp_mont_sub(fp_mont_mul(fp_mont_sub(d, out.x), e), c);
    out.z = fp_mont_double(fp_mont_mul(p.y, p.z));
    return out;
}

// Unscaled Jacobian addition. With H=U2-U1 and r=S2-S1 the result
// uses Z3=H*Z1*Z2. No factors of 2 need to be introduced and cancelled.
inline JacMont jac_add(const JacMont& a, const JacMont& b) noexcept {
    if (jac_is_inf(a)) return b;
    if (jac_is_inf(b)) return a;
    const U384 z1z1 = fp_mont_sqr(a.z);
    const U384 z2z2 = fp_mont_sqr(b.z);
    const U384 u1 = fp_mont_mul(a.x, z2z2);
    const U384 u2 = fp_mont_mul(b.x, z1z1);
    const U384 s1 = fp_mont_mul(fp_mont_mul(a.y, b.z), z2z2);
    const U384 s2 = fp_mont_mul(fp_mont_mul(b.y, a.z), z1z1);
    if (u1 == u2) {
        if (s1 == s2) return jac_double(a);
        return jac_inf();
    }
    const U384 h = fp_mont_sub(u2, u1);
    const U384 i = fp_mont_sqr(h);
    const U384 j = fp_mont_mul(h, i);
    const U384 r_v = fp_mont_sub(s2, s1);
    const U384 v = fp_mont_mul(u1, i);
    JacMont out{};
    out.x = fp_mont_sub(fp_mont_sub(fp_mont_sub(fp_mont_sqr(r_v), j), v), v);
    out.y = fp_mont_sub(fp_mont_mul(fp_mont_sub(v, out.x), r_v), fp_mont_mul(s1, j));
    out.z = fp_mont_mul(fp_mont_mul(a.z, b.z), h);
    return out;
}

// Mixed addition: Jacobian a + affine b (Montgomery x, y; non-infinity).
inline JacMont jac_add_mixed(const JacMont& a, const U384& bx, const U384& by) noexcept {
    if (jac_is_inf(a)) return JacMont{bx, by, kFpR};
    const U384 z1z1 = fp_mont_sqr(a.z);
    const U384 u2 = fp_mont_mul(bx, z1z1);
    const U384 s2 = fp_mont_mul(fp_mont_mul(by, a.z), z1z1);
    if (a.x == u2) {
        if (a.y == s2) return jac_double(a);
        return jac_inf();
    }
    const U384 h = fp_mont_sub(u2, a.x);
    const U384 i = fp_mont_sqr(h);
    const U384 j = fp_mont_mul(h, i);
    const U384 r_v = fp_mont_sub(s2, a.y);
    const U384 v = fp_mont_mul(a.x, i);
    JacMont out{};
    out.x = fp_mont_sub(fp_mont_sub(fp_mont_sub(fp_mont_sqr(r_v), j), v), v);
    out.y = fp_mont_sub(fp_mont_mul(fp_mont_sub(v, out.x), r_v), fp_mont_mul(a.y, j));
    out.z = fp_mont_mul(a.z, h);
    return out;
}

inline JacMont jac_mul_u64(const JacMont& base, u64 scalar) noexcept {
    if (jac_is_inf(base) || scalar == 0) return jac_inf();
    JacMont acc = jac_inf();
    for (int bit = 63; bit >= 0; --bit) {
        if (!jac_is_inf(acc)) acc = jac_double(acc);
        if ((scalar >> bit) & 1ULL) acc = jac_add(acc, base);
    }
    return acc;
}

inline JacMont jac_mul_u64_affine(const U384& bx, const U384& by, u64 scalar) noexcept {
    if (scalar == 0) return jac_inf();
    JacMont acc = jac_inf();
    for (int bit = 63; bit >= 0; --bit) {
        if (!jac_is_inf(acc)) acc = jac_double(acc);
        if ((scalar >> bit) & 1ULL) acc = jac_add_mixed(acc, bx, by);
    }
    return acc;
}

// Persistent caller-serialized CPU worker pool used by leaf batch primitives
// (affine G1 deserialization, Montgomery Jacobian batch conversion, IPA L/R
// window combination, Pippenger MSM, and safe generator derivation).
// Zero per-call OS thread creation; deterministic exception ordering; no nested
// parallel_for calls permitted.
class PersistentCpuPool {
   public:
    static PersistentCpuPool& instance() {
        static PersistentCpuPool pool;
        return pool;
    }

    std::size_t max_parallelism() noexcept {
        std::lock_guard<std::mutex> call_lk(call_mu_);
        ensure_started_locked();
        return slots_.size() + 1U;
    }

    void parallel_for(std::size_t num_tasks,
                      const std::function<void(std::size_t)>& fn) {
        if (num_tasks == 0U) return;
        if (num_tasks == 1U) {
            fn(0U);
            return;
        }
        std::lock_guard<std::mutex> call_lk(call_mu_);
        ensure_started_locked();
        const std::size_t active = std::min(num_tasks, slots_.size() + 1U);
        if (active <= 1U) {
            for (std::size_t i = 0; i < num_tasks; ++i) fn(i);
            return;
        }

        const std::size_t helper_count = active - 1U;
        std::vector<std::exception_ptr> errs(active);
        task_fn_ = &fn;
        task_count_ = num_tasks;
        active_threads_ = active;
        errs_ = &errs;
        remaining_.store(helper_count, std::memory_order_release);

        // Wake ONLY the exact `helper_count` workers needed (zero thundering herd).
        for (std::size_t w = 0; w < helper_count; ++w) {
            WorkerSlot& s = *slots_[w];
            {
                std::lock_guard<std::mutex> slk(s.mu);
                s.has_job = true;
            }
            s.cv.notify_one();
        }

        // Calling thread executes contiguous lane 0 range [0, num_tasks / active).
        try {
            const std::size_t end0 = num_tasks / active;
            for (std::size_t i = 0; i < end0; ++i) {
                fn(i);
            }
        } catch (...) {
            errs[0] = std::current_exception();
        }

        if (remaining_.load(std::memory_order_acquire) != 0U) {
            std::unique_lock<std::mutex> dlk(done_mu_);
            done_cv_.wait(dlk, [this]() {
                return remaining_.load(std::memory_order_acquire) == 0U;
            });
        }
        task_fn_ = nullptr;
        errs_ = nullptr;

        for (std::exception_ptr& err : errs) {
            if (err) std::rethrow_exception(err);
        }
    }

   private:
    struct WorkerSlot {
        std::mutex mu;
        std::condition_variable cv;
        bool has_job = false;
        bool stop = false;
        std::thread th;
    };

    PersistentCpuPool() = default;
    ~PersistentCpuPool() noexcept {
        for (auto& sp : slots_) {
            {
                std::lock_guard<std::mutex> slk(sp->mu);
                sp->stop = true;
            }
            sp->cv.notify_one();
        }
        for (auto& sp : slots_) {
            if (sp->th.joinable()) sp->th.join();
        }
    }

    void ensure_started_locked() noexcept {
        if (started_) return;
        started_ = true;
        const unsigned hw = std::thread::hardware_concurrency();
        const std::size_t desired_total =
            (hw <= 1U) ? 1U : std::min<std::size_t>(hw, 24U);
        const std::size_t desired_helpers = desired_total - 1U;
        try {
            slots_.reserve(desired_helpers);
            for (std::size_t w = 0; w < desired_helpers; ++w) {
                const std::size_t lane = w + 1U;
                std::unique_ptr<WorkerSlot> slot(new WorkerSlot());
                WorkerSlot* raw = slot.get();
                raw->th = std::thread([this, raw, lane]() { worker_loop(raw, lane); });
                slots_.push_back(std::move(slot));
            }
        } catch (...) {
            // Keep any already-started helpers, or degrade cleanly to
            // single-threaded execution if allocation or thread creation fails.
        }
    }

    void worker_loop(WorkerSlot* slot, std::size_t lane) noexcept {
        std::unique_lock<std::mutex> slk(slot->mu);
        for (;;) {
            slot->cv.wait(slk, [slot]() { return slot->stop || slot->has_job; });
            if (slot->stop) return;
            slot->has_job = false;
            slk.unlock();

            const std::function<void(std::size_t)>* fn = task_fn_;
            const std::size_t n = task_count_;
            const std::size_t active = active_threads_;
            std::vector<std::exception_ptr>* errs = errs_;
            const std::size_t begin = (n * lane) / active;
            const std::size_t end = (n * (lane + 1U)) / active;
            try {
                for (std::size_t i = begin; i < end; ++i) {
                    (*fn)(i);
                }
            } catch (...) {
                (*errs)[lane] = std::current_exception();
            }

            if (remaining_.fetch_sub(1U, std::memory_order_acq_rel) == 1U) {
                std::lock_guard<std::mutex> dlk(done_mu_);
                done_cv_.notify_one();
            }
            slk.lock();
        }
    }

    std::mutex call_mu_;
    std::mutex done_mu_;
    std::condition_variable done_cv_;
    std::vector<std::unique_ptr<WorkerSlot>> slots_;
    bool started_ = false;
    const std::function<void(std::size_t)>* task_fn_ = nullptr;
    std::size_t task_count_ = 0U;
    std::size_t active_threads_ = 0U;
    std::vector<std::exception_ptr>* errs_ = nullptr;
    std::atomic<std::size_t> remaining_{0U};
};

inline JacMont jac_mul_u128(const JacMont& base, const std::array<u64, 2>& scalar) noexcept {
    if (jac_is_inf(base) || (scalar[0] == 0 && scalar[1] == 0)) return jac_inf();
    JacMont acc = jac_inf();
    for (int bit = 127; bit >= 0; --bit) {
        acc = jac_double(acc);
        if ((scalar[bit / 64] >> (bit % 64)) & 1ULL) acc = jac_add(acc, base);
    }
    return acc;
}

inline JacMont jac_mul_fr(const JacMont& base, const U256& scalar) noexcept {
    if (jac_is_inf(base) || limbs_is_zero(scalar)) return jac_inf();
    // 4-bit windowed scalar multiplication (at most 64 additions vs 128).
    JacMont tbl[16];
    tbl[0] = jac_inf();
    tbl[1] = base;
    for (int i = 2; i < 16; ++i) {
        tbl[i] = (i & 1) ? jac_add(tbl[i - 1], base) : jac_double(tbl[i >> 1]);
    }
    JacMont acc = jac_inf();
    bool started = false;
    for (int limb = 3; limb >= 0; --limb) {
        const u64 w = scalar[limb];
        for (int shift = 60; shift >= 0; shift -= 4) {
            const unsigned nib = static_cast<unsigned>((w >> shift) & 0xFULL);
            if (!started) {
                if (nib != 0U) {
                    acc = tbl[nib];
                    started = true;
                }
            } else {
                acc = jac_double(acc);
                acc = jac_double(acc);
                acc = jac_double(acc);
                acc = jac_double(acc);
                if (nib != 0U) acc = jac_add(acc, tbl[nib]);
            }
        }
    }
    return acc;
}

inline bool jac_equal(const JacMont& a, const JacMont& b) noexcept {
    const bool a_inf = jac_is_inf(a);
    const bool b_inf = jac_is_inf(b);
    if (a_inf || b_inf) return a_inf && b_inf;
    const U384 az2 = fp_mont_sqr(a.z);
    const U384 bz2 = fp_mont_sqr(b.z);
    const U384 az3 = fp_mont_mul(az2, a.z);
    const U384 bz3 = fp_mont_mul(bz2, b.z);
    return fp_mont_mul(a.x, bz2) == fp_mont_mul(b.x, az2) &&
           fp_mont_mul(a.y, bz3) == fp_mont_mul(b.y, az3);
}

inline u64 read_be64(const std::uint8_t* p) noexcept {
    u64 v = 0;
    for (int i = 0; i < 8; ++i) v = (v << 8) | static_cast<u64>(p[i]);
    return v;
}

inline std::uint32_t read_le32(const std::uint8_t* p) noexcept {
    return static_cast<std::uint32_t>(p[0]) |
           (static_cast<std::uint32_t>(p[1]) << 8) |
           (static_cast<std::uint32_t>(p[2]) << 16) |
           (static_cast<std::uint32_t>(p[3]) << 24);
}

inline void write_le32(std::uint32_t v, std::uint8_t* p) noexcept {
    p[0] = static_cast<std::uint8_t>(v & 0xffU);
    p[1] = static_cast<std::uint8_t>((v >> 8) & 0xffU);
    p[2] = static_cast<std::uint8_t>((v >> 16) & 0xffU);
    p[3] = static_cast<std::uint8_t>((v >> 24) & 0xffU);
}

inline std::string limbs_to_hex(const std::uint32_t* limbs, std::size_t n) {
    static const char kHex[] = "0123456789abcdef";
    std::string out = "0x";
    out.reserve(2 + n * 8);
    for (std::size_t i = n; i > 0; --i) {
        const std::uint32_t v = limbs[i - 1];
        for (int shift = 28; shift >= 0; shift -= 4) {
            out += kHex[(v >> shift) & 0xfU];
        }
    }
    return out;
}

inline void append_u32_le(std::string& dst, std::uint32_t v) {
    std::uint8_t b[4];
    write_le32(v, b);
    dst.append(reinterpret_cast<const char*>(b), 4);
}

inline void append_u64_le(std::string& dst, std::uint64_t v) {
    for (int i = 0; i < 8; ++i) {
        dst.push_back(static_cast<char>((v >> (8 * i)) & 0xffU));
    }
}

inline std::uint32_t extract_window(const U256& s, unsigned bit_offset,
                                    unsigned width) noexcept {
    const unsigned limb = bit_offset / 64;
    const unsigned shift = bit_offset % 64;
    u64 val = s[limb] >> shift;
    if (shift + width > 64 && limb + 1 < 4) {
        val |= s[limb + 1] << (64 - shift);
    }
    return static_cast<std::uint32_t>(val & ((1ULL << width) - 1ULL));
}

}  // namespace

// ---- Fr implementation ----

void unit_parallel_for(std::size_t count, const std::function<void(std::size_t)>& fn) {
    PersistentCpuPool::instance().parallel_for(count, fn);
}

UnitFr fr_zero() noexcept { return UnitFr{}; }

UnitFr fr_one() noexcept {
    UnitFr out{};
    out.limbs[0] = 1U;
    return out;
}

bool fr_is_zero(const UnitFr& a) noexcept {
    return limbs_is_zero(fr_to_u256(a));
}

bool fr_is_canonical(const UnitFr& a) noexcept {
    return limbs_lt(fr_to_u256(a), kFrMod);
}

UnitFr fr_from_u64(std::uint64_t value) noexcept {
    U256 u{{value, 0ULL, 0ULL, 0ULL}};
    return u256_to_fr(u);
}

UnitFr fr_from_i64(std::int64_t value) noexcept {
    if (value >= 0) return fr_from_u64(static_cast<std::uint64_t>(value));
    const std::uint64_t mag =
        static_cast<std::uint64_t>(-(value + 1)) + 1ULL;
    return fr_neg(fr_from_u64(mag));
}

UnitFr fr_from_bytes_le32(const std::uint8_t bytes[32]) {
    UnitFr out{};
    for (std::size_t i = 0; i < 8; ++i) {
        out.limbs[i] = read_le32(bytes + 4 * i);
    }
    if (!fr_is_canonical(out)) {
        throw UnitProofError("ERR_NONCANONICAL_FR",
                             "scalar field element >= modulus r");
    }
    return out;
}

void fr_to_bytes_le32(const UnitFr& value, std::uint8_t out[32]) noexcept {
    for (std::size_t i = 0; i < 8; ++i) {
        write_le32(value.limbs[i], out + 4 * i);
    }
}

UnitFr fr_from_wide_be64(const std::uint8_t bytes[64]) noexcept {
    // Horner in 2^128 mod r over 4 big-endian 128-bit chunks (each < 2^128 < r).
    U256 acc_mont{};
    for (int chunk = 0; chunk < 4; ++chunk) {
        U256 c{};
        c[1] = read_be64(bytes + chunk * 16);
        c[0] = read_be64(bytes + chunk * 16 + 8);
        const U256 c_mont = fr_to_mont(c);
        acc_mont = field_add(
            fr_mont_mul(acc_mont, kFrB128Mont),
            c_mont, kFrMod);
    }
    return u256_to_fr(fr_from_mont(acc_mont));
}

UnitFr fr_add(const UnitFr& a, const UnitFr& b) noexcept {
    return u256_to_fr(field_add(fr_to_u256(a), fr_to_u256(b), kFrMod));
}

UnitFr fr_sub(const UnitFr& a, const UnitFr& b) noexcept {
    return u256_to_fr(field_sub(fr_to_u256(a), fr_to_u256(b), kFrMod));
}

UnitFr fr_neg(const UnitFr& a) noexcept {
    return u256_to_fr(field_neg(fr_to_u256(a), kFrMod));
}

UnitFr fr_mul(const UnitFr& a, const UnitFr& b) noexcept {
    // REDC((aR) b) is already in standard representation.
    const U256 am = fr_to_mont(fr_to_u256(a));
    return u256_to_fr(fr_mont_mul(am, fr_to_u256(b)));
}

UnitFr fr_sqr(const UnitFr& a) noexcept { return fr_mul(a, a); }

UnitFr fr_inv(const UnitFr& a) {
    if (fr_is_zero(a)) {
        throw UnitProofError("ERR_DEGENERATE_CHALLENGE",
                             "attempted inversion of zero scalar in Fr");
    }
    const U256 am = fr_to_mont(fr_to_u256(a));
    const U256 inv_m = mont_pow(am, kFrExpRMinus2, kFrR, kFrMod, kFrInv64);
    return u256_to_fr(fr_from_mont(inv_m));
}

UnitFr fr_reciprocal_range_mle(const UnitFr& first, const std::vector<UnitFr>& point) {
    const std::size_t bits = point.size();
    if (!bits || bits > 26U) {
        throw UnitProofError("ERR_BOUNDS", "reciprocal range dimension out of bounds");
    }
    // Keep each subtree as a single fraction in Montgomery form. Interpolating
    // a/b and c/d gives (ad + u*(bc-ad)) / bd. Never cancel a denominator.
    struct Fraction { U256 num, den; };
    std::array<U256, 26> u;
    for (std::size_t k = 0; k < bits; ++k) u[k] = fr_to_mont(fr_to_u256(point[k]));
    auto merge = [&](const Fraction& a, const Fraction& b, std::size_t k) {
        const U256 left = fr_mont_mul(a.num, b.den);
        const U256 right = fr_mont_mul(b.num, a.den);
        const U256 delta = fr_mont_mul(u[k], field_sub(right, left, kFrMod));
        return Fraction{field_add(left, delta, kFrMod),
                        fr_mont_mul(a.den, b.den)};
    };
    const std::size_t chunk_bits = bits <= 12 ? bits : std::max<std::size_t>(12, bits - 4);
    const std::size_t chunk_len = std::size_t{1} << chunk_bits;
    const std::size_t chunks = std::size_t{1} << (bits - chunk_bits);
    std::array<Fraction, 16> roots;
    PersistentCpuPool::instance().parallel_for(chunks, [&](std::size_t t) {
        std::array<Fraction, 26> stack;
        U256 x = fr_to_mont(fr_to_u256(fr_add(first, fr_from_u64(t * chunk_len))));
        for (std::size_t i = 0; i < chunk_len; i += 2) {
            // Adjacent denominators x,x+1 give (x+1-u[0]) / (x*(x+1)).
            const U256 y = field_add(x, kFrR, kFrMod);
            Fraction f{field_sub(y, u[0], kFrMod), fr_mont_mul(x, y)};
            std::size_t k = 1;
            while ((i >> k) & 1U) {
                f = merge(stack[k - 1], f, k);
                ++k;
            }
            stack[k - 1] = f;
            x = field_add(y, kFrR, kFrMod);
        }
        roots[t] = stack[chunk_bits - 1];
    });
    for (std::size_t k = chunk_bits; k < bits; ++k) {
        for (std::size_t i = 0; i < (std::size_t{1} << (bits - k - 1)); ++i) {
            roots[i] = merge(roots[2*i], roots[2*i + 1], k);
        }
    }
    if (limbs_is_zero(roots[0].den)) {
        throw UnitProofError("ERR_LOOKUP_ZERO_DENOM", "range table denominator T[i] + beta == 0");
    }
    const U256 inv = mont_pow(roots[0].den, kFrExpRMinus2, kFrR, kFrMod, kFrInv64);
    return u256_to_fr(fr_from_mont(fr_mont_mul(roots[0].num, inv)));
}

std::string fr_to_hex(const UnitFr& a) {
    return limbs_to_hex(a.limbs.data(), 8);
}

// ---- Fp implementation ----

UnitFp fp_zero() noexcept { return UnitFp{}; }

UnitFp fp_one() noexcept {
    UnitFp out{};
    out.limbs[0] = 1U;
    return out;
}

bool fp_is_zero(const UnitFp& a) noexcept {
    return limbs_is_zero(fp_to_u384(a));
}

bool fp_is_canonical(const UnitFp& a) noexcept {
    return limbs_lt(fp_to_u384(a), kFpMod);
}

UnitFp fp_from_bytes_le48(const std::uint8_t bytes[48]) {
    UnitFp out{};
    for (std::size_t i = 0; i < 12; ++i) {
        out.limbs[i] = read_le32(bytes + 4 * i);
    }
    if (!fp_is_canonical(out)) {
        throw UnitProofError("ERR_NONCANONICAL_FP",
                             "base field element >= modulus p");
    }
    return out;
}

void fp_to_bytes_le48(const UnitFp& value, std::uint8_t out[48]) noexcept {
    for (std::size_t i = 0; i < 12; ++i) {
        write_le32(value.limbs[i], out + 4 * i);
    }
}

UnitFp fp_from_wide_be64(const std::uint8_t bytes[64]) noexcept {
    // Horner in 2^128 mod p over 4 big-endian 128-bit chunks (each < 2^128 < p).
    U384 acc_mont{};
    for (int chunk = 0; chunk < 4; ++chunk) {
        U384 c{};
        c[1] = read_be64(bytes + chunk * 16);
        c[0] = read_be64(bytes + chunk * 16 + 8);
        const U384 c_mont = fp_to_mont(c);
        acc_mont = fp_mont_add(fp_mont_mul(acc_mont, kFpB128Mont), c_mont);
    }
    return u384_to_fp(fp_from_mont(acc_mont));
}

UnitFp fp_add(const UnitFp& a, const UnitFp& b) noexcept {
    return u384_to_fp(field_add(fp_to_u384(a), fp_to_u384(b), kFpMod));
}

UnitFp fp_sub(const UnitFp& a, const UnitFp& b) noexcept {
    return u384_to_fp(field_sub(fp_to_u384(a), fp_to_u384(b), kFpMod));
}

UnitFp fp_neg(const UnitFp& a) noexcept {
    return u384_to_fp(field_neg(fp_to_u384(a), kFpMod));
}

UnitFp fp_mul(const UnitFp& a, const UnitFp& b) noexcept {
    const U384 am = fp_to_mont(fp_to_u384(a));
    return u384_to_fp(fp_mont_mul(am, fp_to_u384(b)));
}

UnitFp fp_sqr(const UnitFp& a) noexcept { return fp_mul(a, a); }

UnitFp fp_inv(const UnitFp& a) {
    if (fp_is_zero(a)) {
        throw UnitProofError("ERR_NONCANONICAL_FP",
                             "attempted inversion of zero in Fp");
    }
    const U384 am = fp_to_mont(fp_to_u384(a));
    return u384_to_fp(fp_from_mont(fp_mont_inv(am)));
}

std::string fp_to_hex(const UnitFp& a) {
    return limbs_to_hex(a.limbs.data(), 12);
}

UnitFp fp_from_mont_limbs(const std::uint32_t mont_limbs[12]) {
    UnitFp raw{};
    for (std::size_t i = 0; i < 12; ++i) raw.limbs[i] = mont_limbs[i];
    if (!fp_is_canonical(raw)) {
        throw UnitProofError("ERR_NONCANONICAL_FP",
                             "Montgomery Fp limb representation >= modulus p");
    }
    return u384_to_fp(fp_from_mont(fp_to_u384(raw)));
}

void fp_to_mont_limbs(const UnitFp& standard,
                      std::uint32_t mont_out[12]) noexcept {
    const UnitFp m = u384_to_fp(fp_to_mont(fp_to_u384(standard)));
    for (std::size_t i = 0; i < 12; ++i) mont_out[i] = m.limbs[i];
}

// ---- G1 implementation ----

UnitG1Affine g1_infinity() noexcept {
    return UnitG1Affine{fp_zero(), fp_zero(), true};
}

UnitG1Affine g1_generator() noexcept {
    return UnitG1Affine{u384_to_fp(kG1GenX), u384_to_fp(kG1GenY), false};
}

bool g1_is_on_curve(const UnitG1Affine& point) noexcept {
    if (point.infinity) return fp_is_zero(point.x) && fp_is_zero(point.y);
    if (!fp_is_canonical(point.x) || !fp_is_canonical(point.y)) return false;
    const U384 xm = fp_to_mont(fp_to_u384(point.x));
    const U384 ym = fp_to_mont(fp_to_u384(point.y));
    const U384 lhs = fp_mont_sqr(ym);
    const U384 rhs = fp_mont_add(fp_mont_mul(fp_mont_sqr(xm), xm), kFpFourMont);
    return lhs == rhs;
}

inline bool g1_mont_is_in_subgroup_on_curve(const U384& xm, const U384& ym) noexcept {
    // Endomorphism prime-order subgroup check (VLUNIT v1.0 Section 2.2):
    // [-x0^2] P == (beta_endo * x, y) using mixed-affine mul for q1 = [|x0|]P.
    const JacMont q1 = jac_mul_u64_affine(xm, ym, kAbsX0);
    const JacMont q2 = jac_mul_u64(q1, kAbsX0);
    const JacMont neg_x0_sq_p = jac_neg(q2);
    const JacMont psi_p{fp_mont_mul(xm, kFpBetaEndoMont), ym, kFpR};
    return jac_equal(neg_x0_sq_p, psi_p);
}

bool g1_is_in_subgroup(const UnitG1Affine& point) noexcept {
    if (point.infinity) return fp_is_zero(point.x) && fp_is_zero(point.y);
    if (!fp_is_canonical(point.x) || !fp_is_canonical(point.y)) return false;
    const U384 xm = fp_to_mont(fp_to_u384(point.x));
    const U384 ym = fp_to_mont(fp_to_u384(point.y));
    const U384 lhs = fp_mont_sqr(ym);
    const U384 rhs = fp_mont_add(fp_mont_mul(fp_mont_sqr(xm), xm), kFpFourMont);
    if (lhs != rhs) return false;
    return g1_mont_is_in_subgroup_on_curve(xm, ym);
}

namespace {
// Points recur across an IPA, its encoding, and subsequent records. Only cache
// finite points that have passed the full check. The index is not a fingerprint:
// a hit requires both full coordinates, even on collisions.
UnitG1Affine& validation_slot(const UnitG1Affine& p) noexcept {
    static thread_local std::array<UnitG1Affine, 256> checked{};
    return checked[p.x.limbs[0] & 255U];
}
}  // namespace

void g1_validate_or_throw(const UnitG1Affine& point) {
    if (!fp_is_canonical(point.x) || !fp_is_canonical(point.y)) {
        throw UnitProofError("ERR_NONCANONICAL_FP",
                             "G1 affine coordinate >= modulus p");
    }
    if (point.infinity) {
        if (!fp_is_zero(point.x) || !fp_is_zero(point.y)) {
            throw UnitProofError("ERR_POINT_NOT_ON_CURVE",
                                 "non-canonical G1 infinity sentinel");
        }
        return;
    }
    auto& checked = validation_slot(point);
    if (checked == point) return;
    // Single-pass Montgomery conversion + curve equation + prime-order subgroup check.
    const U384 xm = fp_to_mont(fp_to_u384(point.x));
    const U384 ym = fp_to_mont(fp_to_u384(point.y));
    const U384 lhs = fp_mont_sqr(ym);
    const U384 rhs = fp_mont_add(fp_mont_mul(fp_mont_sqr(xm), xm), kFpFourMont);
    if (lhs != rhs) {
        throw UnitProofError("ERR_POINT_NOT_ON_CURVE",
                             "G1 point does not satisfy y^2 = x^3 + 4");
    }
    if (!g1_mont_is_in_subgroup_on_curve(xm, ym)) {
        throw UnitProofError("ERR_POINT_NOT_IN_SUBGROUP",
                             "G1 point failed prime-order subgroup check");
    }
    checked = point;
}

void g1_validate_batch_or_throw(const std::vector<UnitG1Affine>& points) {
    unit_parallel_for(points.size(), [&](std::size_t i) {
        g1_validate_or_throw(points[i]);
    });
}

UnitG1Affine g1_from_bytes_aff96(const std::uint8_t bytes[96]) {
    const UnitFp x = fp_from_bytes_le48(bytes);
    const UnitFp y = fp_from_bytes_le48(bytes + 48);
    if (fp_is_zero(x) && fp_is_zero(y)) {
        return g1_infinity();
    }
    UnitG1Affine point{x, y, false};
    g1_validate_or_throw(point);
    return point;
}

void g1_to_bytes_aff96(const UnitG1Affine& point,
                       std::uint8_t out[96]) noexcept {
    if (point.infinity) {
        std::memset(out, 0, 96);
        return;
    }
    fp_to_bytes_le48(point.x, out);
    fp_to_bytes_le48(point.y, out + 48);
}

std::vector<UnitG1Affine> g1_batch_from_bytes_aff96(const std::uint8_t* bytes,
                                                   std::size_t count) {
    std::vector<UnitG1Affine> out(count);
    if (count == 0) return out;
    if (!bytes) {
        throw UnitProofError("ERR_BOUNDS", "null G1 affine batch pointer");
    }
    unit_parallel_for(count, [&](std::size_t i) {
        out[i] = g1_from_bytes_aff96(bytes + i * 96U);
    });
    return out;
}

UnitG1Affine g1_from_mont_jacobian_checked(const std::uint32_t x[12],
                                            const std::uint32_t y[12],
                                            const std::uint32_t z[12]) {
    UnitFp xm{}, ym{}, zm{};
    for (std::size_t i = 0; i < 12; ++i) {
        xm.limbs[i] = x[i];
        ym.limbs[i] = y[i];
        zm.limbs[i] = z[i];
    }
    if (!fp_is_canonical(xm) || !fp_is_canonical(ym) || !fp_is_canonical(zm)) {
        throw UnitProofError("ERR_NONCANONICAL_FP",
                             "non-canonical base field element");
    }
    const U384 xu = fp_to_u384(xm);
    const U384 yu = fp_to_u384(ym);
    const U384 zu = fp_to_u384(zm);
    if (limbs_is_zero(zu)) {
        // Unique canonical Montgomery Jacobian infinity encoding matching
        // blstrs__g1__G1Affine_ZERO = (0, Fp_ONE_mont, 0). Reject arbitrary
        // (X, Y, 0) tuples to prevent Jacobian infinity malleability.
        if (limbs_is_zero(xu) && yu == kFpR) {
            return g1_infinity();
        }
        throw UnitProofError("ERR_POINT_NOT_ON_CURVE",
                             "non-canonical Jacobian infinity representation");
    }
    const JacMont jac{xu, yu, zu};
    const UnitG1Affine affine = jac_to_affine(jac);
    g1_validate_or_throw(affine);
    return affine;
}

namespace {

void convert_mont_jacobian_chunk_checked(const UnitMontJacobian* points,
                                         UnitG1Affine* out,
                                         std::size_t begin,
                                         std::size_t end) {
    const std::size_t len = end - begin;
    if (len == 0U) return;
    // Montgomery batch Z-inversion across all finite points in [begin, end):
    // 1 fp_mont_inv per chunk instead of 1 per point, while preserving exact
    // canonicality, unique Z==0 infinity representation, on-curve, and prime-order
    // subgroup checks for every element.
    std::vector<std::size_t> fin_idx;
    std::vector<U384> fin_x, fin_y, fin_z, prefix;
    fin_idx.reserve(len);
    fin_x.reserve(len);
    fin_y.reserve(len);
    fin_z.reserve(len);
    prefix.reserve(len);
    U384 prod = kFpR;
    bool has_scan_err = false;
    const char* scan_err_code = nullptr;
    const char* scan_err_msg = nullptr;
    for (std::size_t i = begin; i < end; ++i) {
        UnitFp xm{}, ym{}, zm{};
        for (std::size_t l = 0; l < 12; ++l) {
            xm.limbs[l] = points[i].x[l];
            ym.limbs[l] = points[i].y[l];
            zm.limbs[l] = points[i].z[l];
        }
        if (!fp_is_canonical(xm) || !fp_is_canonical(ym) || !fp_is_canonical(zm)) {
            has_scan_err = true;
            scan_err_code = "ERR_NONCANONICAL_FP";
            scan_err_msg = "non-canonical base field element";
            break;
        }
        const U384 xu = fp_to_u384(xm);
        const U384 yu = fp_to_u384(ym);
        const U384 zu = fp_to_u384(zm);
        if (limbs_is_zero(zu)) {
            if (limbs_is_zero(xu) && yu == kFpR) {
                out[i] = g1_infinity();
            } else {
                has_scan_err = true;
                scan_err_code = "ERR_POINT_NOT_ON_CURVE";
                scan_err_msg = "non-canonical Jacobian infinity representation";
                break;
            }
        } else {
            fin_idx.push_back(i);
            fin_x.push_back(xu);
            fin_y.push_back(yu);
            fin_z.push_back(zu);
            prod = fp_mont_mul(prod, zu);
            prefix.push_back(prod);
        }
    }
    const std::size_t n_fin = fin_idx.size();
    if (n_fin > 0U) {
        U384 inv_acc = fp_mont_inv(prod);
        for (std::size_t k = n_fin; k > 0U; --k) {
            const std::size_t j = k - 1U;
            const U384 z_inv = (j > 0U) ? fp_mont_mul(prefix[j - 1U], inv_acc) : inv_acc;
            inv_acc = fp_mont_mul(inv_acc, fin_z[j]);
            prefix[j] = z_inv;
        }
        // Validate finite points strictly in ascending index order so the first
        // failing error code matches sequential checking regardless of chunking.
        for (std::size_t j = 0U; j < n_fin; ++j) {
            const U384 z_inv = prefix[j];
            const U384 z_inv2 = fp_mont_sqr(z_inv);
            const U384 z_inv3 = fp_mont_mul(z_inv2, z_inv);
            const U384 ax_m = fp_mont_mul(fin_x[j], z_inv2);
            const U384 ay_m = fp_mont_mul(fin_y[j], z_inv3);
            const U384 lhs = fp_mont_sqr(ay_m);
            const U384 rhs = fp_mont_add(fp_mont_mul(fp_mont_sqr(ax_m), ax_m), kFpFourMont);
            if (lhs != rhs) {
                throw UnitProofError("ERR_POINT_NOT_ON_CURVE",
                                     "G1 point does not satisfy y^2 = x^3 + 4");
            }
            if (!g1_mont_is_in_subgroup_on_curve(ax_m, ay_m)) {
                throw UnitProofError("ERR_POINT_NOT_IN_SUBGROUP",
                                     "G1 point failed prime-order subgroup check");
            }
            out[fin_idx[j]] = UnitG1Affine{
                u384_to_fp(fp_from_mont(ax_m)),
                u384_to_fp(fp_from_mont(ay_m)),
                false};
        }
    }
    if (has_scan_err) {
        throw UnitProofError(scan_err_code, scan_err_msg);
    }
}

}  // namespace

std::vector<UnitG1Affine> g1_batch_from_mont_jacobian_checked(
    const std::vector<UnitMontJacobian>& points) {
    const std::size_t count = points.size();
    std::vector<UnitG1Affine> out(count);
    if (count == 0) return out;
    if (count < 4U) {
        convert_mont_jacobian_chunk_checked(points.data(), out.data(), 0U, count);
        return out;
    }
    PersistentCpuPool& pool = PersistentCpuPool::instance();
    const std::size_t chunks = std::min(pool.max_parallelism(), count);
    pool.parallel_for(chunks, [&](std::size_t t) {
        const std::size_t begin = (count * t) / chunks;
        const std::size_t end = (count * (t + 1U)) / chunks;
        convert_mont_jacobian_chunk_checked(points.data(), out.data(), begin, end);
    });
    return out;
}

namespace {
JacMont checked_mont_window(const UnitMontJacobian& cur_in) {
    UnitFp xm{}, ym{}, zm{};
    for (std::size_t i = 0; i < 12; ++i) {
        xm.limbs[i] = cur_in.x[i];
        ym.limbs[i] = cur_in.y[i];
        zm.limbs[i] = cur_in.z[i];
    }
    if (!fp_is_canonical(xm) || !fp_is_canonical(ym) || !fp_is_canonical(zm)) {
        throw UnitProofError("ERR_NONCANONICAL_FP",
                             "non-canonical base field element");
    }
    const U384 xu = fp_to_u384(xm);
    const U384 yu = fp_to_u384(ym);
    const U384 zu = fp_to_u384(zm);
    if (limbs_is_zero(zu)) {
        if (limbs_is_zero(xu) && yu == kFpR) {
            return jac_inf();
        }
        throw UnitProofError(
            "ERR_POINT_NOT_ON_CURVE",
            "non-canonical Jacobian infinity representation");
    }
    const U384 lhs = fp_mont_sqr(yu);
    const U384 x2 = fp_mont_sqr(xu);
    const U384 x3 = fp_mont_mul(x2, xu);
    const U384 z2 = fp_mont_sqr(zu);
    const U384 z4 = fp_mont_sqr(z2);
    const U384 z6 = fp_mont_mul(z4, z2);
    const U384 rhs = fp_mont_add(x3, fp_mont_mul(kFpFourMont, z6));
    if (lhs != rhs) {
        throw UnitProofError(
            "ERR_POINT_NOT_ON_CURVE",
            "Montgomery Jacobian window point is not on G1 curve");
    }
    return JacMont{xu, yu, zu};
}
}  // namespace

UnitG1Affine g1_combine_mont_jacobian_windows_checked(
    const UnitMontJacobian* windows,
    std::size_t count,
    unsigned window_bits) {
    if (window_bits == 0U || window_bits > 16U) {
        throw UnitProofError(
            "ERR_BOUNDS",
            "g1_combine_mont_jacobian_windows_checked invalid window_bits");
    }
    if (count == 0U) return g1_infinity();
    if (!windows) {
        throw UnitProofError(
            "ERR_BOUNDS",
            "g1_combine_mont_jacobian_windows_checked null windows pointer");
    }

    JacMont acc = jac_inf();
    for (std::size_t w = count; w > 0U; --w) {
        if (w < count && !jac_is_inf(acc)) {
            for (unsigned d = 0U; d < window_bits; ++d) {
                acc = jac_double(acc);
            }
        }
        const UnitMontJacobian& cur_in = windows[w - 1U];
        acc = jac_add(acc, checked_mont_window(cur_in));
    }
    const UnitG1Affine affine = jac_to_affine(acc);
    g1_validate_or_throw(affine);
    return affine;
}

namespace {

JacMont combine_windows_with_uprime_jac(const UnitMontJacobian* windows,
                                        std::size_t count,
                                        unsigned window_bits,
                                        const UnitIpaUPrimeTable& tbl,
                                        const U256& scalar_u256,
                                        const UnitIpaUPrimeTable* blind_tbl,
                                        const U256* blind_u256) {
    if (window_bits != 3U && window_bits != 4U) {
        throw UnitProofError("ERR_BOUNDS",
                             "g1_combine_ipa_lr_checked requires window_bits in {3, 4}");
    }
    const std::size_t min_windows = (window_bits == 3U) ? 85U : 64U;
    if (count < min_windows) {
        throw UnitProofError("ERR_BOUNDS",
                             "g1_combine_ipa_lr_checked window count insufficient for 255-bit Fr");
    }
    if (!windows) {
        throw UnitProofError("ERR_BOUNDS",
                             "g1_combine_ipa_lr_checked null windows pointer");
    }
    const bool use_uprime = tbl.valid && !limbs_is_zero(scalar_u256);
    const bool use_blind =
        (blind_tbl != nullptr && blind_u256 != nullptr &&
         blind_tbl->valid && !limbs_is_zero(*blind_u256));
    JacMont acc = jac_inf();
    for (std::size_t w = count; w > 0U; --w) {
        if (w < count && !jac_is_inf(acc)) {
            acc = jac_double(acc);
            acc = jac_double(acc);
            acc = jac_double(acc);
            if (window_bits == 4U) {
                acc = jac_double(acc);
            }
        }
        const std::size_t idx = w - 1U;
        acc = jac_add(acc, checked_mont_window(windows[idx]));
        auto add_table_window = [&](const UnitIpaUPrimeTable& t, const U256& s) {
            if (window_bits == 3U) {
                const unsigned bit_off = static_cast<unsigned>(idx * 3U);
                if (bit_off < 256U) {
                    const unsigned width = std::min<unsigned>(3U, 256U - bit_off);
                    const std::uint32_t digit = extract_window(s, bit_off, width);
                    if (digit != 0U) {
                        acc = jac_add_mixed(acc, t.x_mont[digit - 1U], t.y_mont[digit - 1U]);
                    }
                }
            } else if (idx < 64U) {
                // Non-propagating signed 4-bit Booth digit in [-8, +8]:
                // carry_in = bit(4*idx - 1), valid for every canonical 0 <= s < r < 2^255.
                const unsigned bit_off = static_cast<unsigned>(idx * 4U);
                const int u_k = static_cast<int>(extract_window(s, bit_off, 4U));
                const int carry_in = (idx == 0U)
                                         ? 0
                                         : static_cast<int>(extract_window(s, bit_off - 1U, 1U));
                const int raw = u_k + carry_in;
                const int digit = (u_k >= 8) ? (raw - 16) : raw;
                if (digit > 0) {
                    acc = jac_add_mixed(
                        acc, t.x_mont[static_cast<std::size_t>(digit - 1)],
                        t.y_mont[static_cast<std::size_t>(digit - 1)]);
                } else if (digit < 0) {
                    acc = jac_add_mixed(
                        acc, t.x_mont[static_cast<std::size_t>(-digit - 1)],
                        t.neg_y_mont[static_cast<std::size_t>(-digit - 1)]);
                }
            }
        };
        if (use_uprime) add_table_window(tbl, scalar_u256);
        if (use_blind) add_table_window(*blind_tbl, *blind_u256);
    }
    return acc;
}

}  // namespace

UnitIpaUPrimeTable g1_build_ipa_uprime_table(const UnitG1Affine& u_prime) {
    g1_validate_or_throw(u_prime);
    UnitIpaUPrimeTable tbl{};
    if (u_prime.infinity) return tbl;
    const JacMont base = affine_to_jac(u_prime);
    JacMont pts[8];
    pts[0] = base;
    pts[1] = jac_double(base);
    for (int i = 2; i < 8; ++i) {
        pts[i] = jac_add_mixed(pts[i - 1], base.x, base.y);
    }
    // Batch invert Z coordinates of pts[1..7] with 1 fp_mont_inv!
    tbl.x_mont[0] = base.x;
    tbl.y_mont[0] = base.y;
    tbl.neg_y_mont[0] = fp_mont_neg(base.y);
    U384 prefix[7];
    U384 prod = kFpR;
    for (int i = 0; i < 7; ++i) {
        prod = fp_mont_mul(prod, pts[i + 1].z);
        prefix[i] = prod;
    }
    U384 inv_acc = fp_mont_inv(prod);
    for (int i = 6; i >= 0; --i) {
        const U384 z_inv = (i > 0) ? fp_mont_mul(prefix[i - 1], inv_acc) : inv_acc;
        inv_acc = fp_mont_mul(inv_acc, pts[i + 1].z);
        const U384 z_inv2 = fp_mont_sqr(z_inv);
        const U384 z_inv3 = fp_mont_mul(z_inv2, z_inv);
        tbl.x_mont[i + 1] = fp_mont_mul(pts[i + 1].x, z_inv2);
        tbl.y_mont[i + 1] = fp_mont_mul(pts[i + 1].y, z_inv3);
        tbl.neg_y_mont[i + 1] = fp_mont_neg(tbl.y_mont[i + 1]);
    }
    tbl.valid = true;
    return tbl;
}

void g1_combine_ipa_lr_checked(const UnitMontJacobian* win_l,
                               const UnitMontJacobian* win_r,
                               std::size_t count,
                               unsigned window_bits,
                               const UnitIpaUPrimeTable& uprime_tbl,
                               const UnitFr& c_l,
                               const UnitFr& c_r,
                               UnitG1Affine& L_out,
                               UnitG1Affine& R_out,
                               const UnitIpaUPrimeTable* blind_tbl,
                               const UnitFr* b_l,
                               const UnitFr* b_r) {
    if (!fr_is_canonical(c_l) || !fr_is_canonical(c_r)) {
        throw UnitProofError("ERR_NONCANONICAL_FR",
                             "non-canonical Fr scalar in g1_combine_ipa_lr_checked");
    }
    if ((b_l != nullptr && !fr_is_canonical(*b_l)) ||
        (b_r != nullptr && !fr_is_canonical(*b_r))) {
        throw UnitProofError("ERR_NONCANONICAL_FR",
                             "non-canonical blinder scalar in g1_combine_ipa_lr_checked");
    }
    const U256 cl_u = fr_to_u256(c_l);
    const U256 cr_u = fr_to_u256(c_r);
    U256 bl_u{};
    U256 br_u{};
    const U256* bl_ptr = nullptr;
    const U256* br_ptr = nullptr;
    if (blind_tbl != nullptr && b_l != nullptr) {
        bl_u = fr_to_u256(*b_l);
        bl_ptr = &bl_u;
    }
    if (blind_tbl != nullptr && b_r != nullptr) {
        br_u = fr_to_u256(*b_r);
        br_ptr = &br_u;
    }
    JacMont acc_l{}, acc_r{};
    PersistentCpuPool& pool = PersistentCpuPool::instance();
    pool.parallel_for(2U, [&](std::size_t side) {
        if (side == 0U) {
            acc_l = combine_windows_with_uprime_jac(
                win_l, count, window_bits, uprime_tbl, cl_u, blind_tbl, bl_ptr);
        } else {
            acc_r = combine_windows_with_uprime_jac(
                win_r, count, window_bits, uprime_tbl, cr_u, blind_tbl, br_ptr);
        }
    });

    const bool l_inf = jac_is_inf(acc_l);
    const bool r_inf = jac_is_inf(acc_r);
    if (!l_inf && !r_inf) {
        const U384 prod = fp_mont_mul(acc_l.z, acc_r.z);
        const U384 inv_prod = fp_mont_inv(prod);
        const U384 zl_inv = fp_mont_mul(inv_prod, acc_r.z);
        const U384 zr_inv = fp_mont_mul(inv_prod, acc_l.z);
        const U384 zl2 = fp_mont_sqr(zl_inv);
        const U384 zl3 = fp_mont_mul(zl2, zl_inv);
        const U384 zr2 = fp_mont_sqr(zr_inv);
        const U384 zr3 = fp_mont_mul(zr2, zr_inv);
        L_out = UnitG1Affine{
            u384_to_fp(fp_from_mont(fp_mont_mul(acc_l.x, zl2))),
            u384_to_fp(fp_from_mont(fp_mont_mul(acc_l.y, zl3))),
            false};
        R_out = UnitG1Affine{
            u384_to_fp(fp_from_mont(fp_mont_mul(acc_r.x, zr2))),
            u384_to_fp(fp_from_mont(fp_mont_mul(acc_r.y, zr3))),
            false};
    } else {
        L_out = jac_to_affine(acc_l);
        R_out = jac_to_affine(acc_r);
    }
    // Validate L_out and R_out prime-order subgroup membership in parallel.
    pool.parallel_for(2U, [&](std::size_t side) {
        g1_validate_or_throw(side == 0U ? L_out : R_out);
    });
    if (!R_out.infinity) validation_slot(R_out) = R_out;
}

void g1_to_mont_jacobian(const UnitG1Affine& point,
                         std::uint32_t x[12],
                         std::uint32_t y[12],
                         std::uint32_t z[12]) noexcept {
    if (point.infinity) {
        const UnitFp one_m = u384_to_fp(kFpR);
        for (std::size_t i = 0; i < 12; ++i) {
            x[i] = 0U;
            y[i] = one_m.limbs[i];
            z[i] = 0U;
        }
        return;
    }
    fp_to_mont_limbs(point.x, x);
    fp_to_mont_limbs(point.y, y);
    const UnitFp one_m = u384_to_fp(kFpR);
    for (std::size_t i = 0; i < 12; ++i) z[i] = one_m.limbs[i];
}

UnitG1Affine g1_neg(const UnitG1Affine& a) noexcept {
    if (a.infinity) return a;
    return UnitG1Affine{a.x, fp_neg(a.y), false};
}

UnitG1Affine g1_double(const UnitG1Affine& a) noexcept {
    return jac_to_affine(jac_double(affine_to_jac(a)));
}

UnitG1Affine g1_add(const UnitG1Affine& a, const UnitG1Affine& b) noexcept {
    if (a.infinity) return b;
    if (b.infinity) return a;
    return jac_to_affine(jac_add_mixed(affine_to_jac(a),
                                       fp_to_mont(fp_to_u384(b.x)),
                                       fp_to_mont(fp_to_u384(b.y))));
}

namespace {

struct FixedBase8Table {
    UnitG1Affine base{};
    std::vector<U384> x_mont;  // 32 * 255 entries: window w, digit d in [1..255] -> w*255 + (d-1)
    std::vector<U384> y_mont;

    explicit FixedBase8Table(const UnitG1Affine& pt) : base(pt), x_mont(32U * 255U), y_mont(32U * 255U) {
        std::vector<JacMont> jac(32U * 255U);
        JacMont cur_base = affine_to_jac(pt);
        for (unsigned w = 0; w < 32U; ++w) {
            const std::size_t off = static_cast<std::size_t>(w) * 255U;
            jac[off] = cur_base;
            for (unsigned d = 1U; d < 255U; ++d) {
                jac[off + d] = jac_add(jac[off + d - 1U], cur_base);
            }
            if (w + 1U < 32U) {
                cur_base = jac_add(jac[off + 254U], cur_base);  // 256 * cur_base == 2^8 * cur_base
            }
        }
        // Single Montgomery batch inversion across all 8,160 points.
        const std::size_t total = jac.size();
        std::vector<U384> prefix(total);
        U384 prod = kFpR;
        for (std::size_t i = 0; i < total; ++i) {
            prod = fp_mont_mul(prod, jac[i].z);
            prefix[i] = prod;
        }
        U384 inv_acc = fp_mont_inv(prod);
        for (std::size_t i = total; i-- > 0;) {
            const U384 z_inv = (i > 0U) ? fp_mont_mul(prefix[i - 1U], inv_acc) : inv_acc;
            inv_acc = fp_mont_mul(inv_acc, jac[i].z);
            const U384 z_inv2 = fp_mont_sqr(z_inv);
            const U384 z_inv3 = fp_mont_mul(z_inv2, z_inv);
            x_mont[i] = fp_mont_mul(jac[i].x, z_inv2);
            y_mont[i] = fp_mont_mul(jac[i].y, z_inv3);
        }
    }

    JacMont mul_jac(const U256& sc) const noexcept {
        JacMont acc = jac_inf();
        for (unsigned w = 0; w < 32U; ++w) {
            const unsigned limb = w >> 3;
            const unsigned shift = (w & 7U) << 3;
            const unsigned byte = static_cast<unsigned>((sc[limb] >> shift) & 0xFFULL);
            if (byte != 0U) {
                const std::size_t idx = static_cast<std::size_t>(w) * 255U + (byte - 1U);
                acc = jac_add_mixed(acc, x_mont[idx], y_mont[idx]);
            }
        }
        return acc;
    }
};

struct Suite1FixedTables {
    FixedBase8Table u_tbl;
    FixedBase8Table h_tbl;
    Suite1FixedTables()
        : u_tbl(derive_safe_generator(kGeneratorSuiteSha256TaiCofactorV1, "hyrax-ipa-u", 0ULL)),
          h_tbl(derive_safe_generator(kGeneratorSuiteSha256TaiCofactorV1, "hyrax-blind", 0ULL)) {}
};

const Suite1FixedTables& suite1_fixed_tables() {
    static const Suite1FixedTables kTables;
    return kTables;
}

inline JacMont jac_mul_pt_fast(const UnitG1Affine& a, const U256& sc) {
    if (a.infinity || limbs_is_zero(sc)) return jac_inf();
    if (sc[0] == 1 && !(sc[1] | sc[2] | sc[3])) return affine_to_jac(a);
    const Suite1FixedTables& ft = suite1_fixed_tables();
    if (a == ft.u_tbl.base) return ft.u_tbl.mul_jac(sc);
    if (a == ft.h_tbl.base) return ft.h_tbl.mul_jac(sc);
    return jac_mul_fr(affine_to_jac(a), sc);
}

}  // namespace

void g1_finish_ipa_lr_checked(const UnitMontJacobian* sums, std::size_t per_side,
                              const UnitG1Affine& u, const UnitFr& u_l, const UnitFr& u_r,
                              const UnitG1Affine* h, const UnitFr& h_l, const UnitFr& h_r,
                              UnitG1Affine& l_out, UnitG1Affine& r_out,
                              bool binary_windows) {
    if (!sums || !per_side || per_side > 32768U) {
        throw UnitProofError("ERR_BOUNDS", "invalid IPA partial sum count");
    }
    if (!fr_is_canonical(u_l) || !fr_is_canonical(u_r) ||
        !fr_is_canonical(h_l) || !fr_is_canonical(h_r)) {
        throw UnitProofError("ERR_NONCANONICAL_FR", "non-canonical IPA term");
    }
    g1_validate_or_throw(u);
    if (h) g1_validate_or_throw(*h);
    UnitG1Affine result[2];
    PersistentCpuPool::instance().parallel_for(2, [&](std::size_t side) {
        JacMont acc = jac_inf();
        for (std::size_t i = per_side; i-- > 0;) {
            if (binary_windows) acc = jac_double(acc);
            acc = jac_add(acc, checked_mont_window(sums[side*per_side + i]));
        }
        acc = jac_add(acc, jac_mul_pt_fast(u, fr_to_u256(side ? u_r : u_l)));
        if (h) acc = jac_add(acc, jac_mul_pt_fast(*h, fr_to_u256(side ? h_r : h_l)));
        result[side] = jac_to_affine(acc);
        g1_validate_or_throw(result[side]);
    });
    l_out = result[0];
    r_out = result[1];
    if (!r_out.infinity) validation_slot(r_out) = r_out;
}

UnitG1Affine g1_mul(const UnitG1Affine& a, const UnitFr& scalar) noexcept {
    if (a.infinity || fr_is_zero(scalar)) return g1_infinity();
    return jac_to_affine(jac_mul_pt_fast(a, fr_to_u256(scalar)));
}

namespace {

// Simultaneous 4-bit signed scalar multiplication shares the doubling chain
// across all variable bases. Fixed-base terms use their existing 8-bit comb.
JacMont small_msm(const UnitG1Affine* points, const UnitFr* scalars, std::size_t n) {
    struct Term {
        JacMont table[8];
        U256 scalar;
    };
    Term terms[16];
    std::size_t active = 0;
    JacMont fixed = jac_inf();
    const auto& ft = suite1_fixed_tables();
    for (std::size_t i = 0; i < n; ++i) {
        const auto& p = points[i];
        const auto& s = scalars[i];
        if (p.infinity || fr_is_zero(s)) continue;
        if (p == ft.u_tbl.base || p == ft.h_tbl.base || s == fr_one()) {
            fixed = jac_add(fixed, jac_mul_pt_fast(p, fr_to_u256(s)));
            continue;
        }
        Term& t = terms[active++];
        t.scalar = fr_to_u256(s);
        t.table[0] = affine_to_jac(p);
        for (unsigned j = 2; j <= 8; ++j) {
            t.table[j-1] = j % 2 ? jac_add_mixed(t.table[j-2], t.table[0].x, t.table[0].y)
                                 : jac_double(t.table[j/2-1]);
        }
    }
    if (!active) return fixed;
    JacMont acc = jac_inf();
    for (int bit = 252; bit >= 0; bit -= 4) {
        if (!jac_is_inf(acc)) {
            for (unsigned k = 0; k < 4; ++k) acc = jac_double(acc);
        }
        for (std::size_t i = 0; i < active; ++i) {
            const auto& t = terms[i];
            const int nibble = static_cast<int>((t.scalar[bit / 64] >> (bit % 64)) & 15U);
            const int carry = bit ? ((t.scalar[(bit-1) / 64] >> ((bit-1) % 64)) & 1U) : 0;
            const int digit = nibble + carry - (nibble >= 8 ? 16 : 0);
            if (digit > 0) acc = jac_add(acc, t.table[digit-1]);
            if (digit < 0) acc = jac_add(acc, jac_neg(t.table[-digit-1]));
        }
    }
    return jac_add(acc, fixed);
}

UnitG1Affine g1_msm_range(const UnitG1Affine* points,
                          const UnitFr* scalars,
                          std::size_t n) {
    if (n == 0) return g1_infinity();
    for (std::size_t i = 0; i < n; ++i) {
        if (!fr_is_canonical(scalars[i])) {
            throw UnitProofError("ERR_NONCANONICAL_FR",
                                 "non-canonical Fr scalar in g1_msm");
        }
    }
    if (n == 1) return g1_mul(points[0], scalars[0]);
    if (n <= 16) return jac_to_affine(small_msm(points, scalars, n));

    // Pippenger bucket MSM with adaptive window width c in [4, 10].
    unsigned c = 4;
    if (n >= 64) c = 6;
    if (n >= 256) c = 8;
    if (n >= 4096) c = 10;
    const std::size_t num_buckets = (static_cast<std::size_t>(1) << c) - 1;
    const unsigned num_windows = (255 + c - 1) / c;

    std::vector<U384> px(n), py(n);
    std::vector<U256> sc(n);
    std::vector<std::uint8_t> active(n, 0);
    for (std::size_t i = 0; i < n; ++i) {
        sc[i] = fr_to_u256(scalars[i]);
        if (!points[i].infinity && !limbs_is_zero(sc[i])) {
            px[i] = fp_to_mont(fp_to_u384(points[i].x));
            py[i] = fp_to_mont(fp_to_u384(points[i].y));
            active[i] = 1;
        }
    }

    std::vector<JacMont> buckets(num_buckets);
    JacMont total = jac_inf();
    for (unsigned w = num_windows; w > 0; --w) {
        if (w < num_windows) {
            for (unsigned d = 0; d < c; ++d) total = jac_double(total);
        }
        std::fill(buckets.begin(), buckets.end(), jac_inf());
        const unsigned bit_offset = (w - 1) * c;
        const unsigned win_bits = std::min<unsigned>(c, 255 - bit_offset);
        for (std::size_t i = 0; i < n; ++i) {
            if (!active[i]) continue;
            const std::uint32_t digit = extract_window(sc[i], bit_offset, win_bits);
            if (digit != 0) {
                buckets[digit - 1] = jac_add_mixed(buckets[digit - 1], px[i], py[i]);
            }
        }
        JacMont running = jac_inf();
        JacMont window_sum = jac_inf();
        for (std::size_t b = num_buckets; b > 0; --b) {
            if (!jac_is_inf(buckets[b - 1])) {
                running = jac_add(running, buckets[b - 1]);
            }
            if (!jac_is_inf(running)) {
                window_sum = jac_add(window_sum, running);
            }
        }
        total = jac_add(total, window_sum);
    }
    return jac_to_affine(total);
}

std::size_t worker_count_for(std::size_t work_items, std::size_t min_per_worker) {
    if (work_items < min_per_worker * 2) return 1;
    const unsigned hw = std::thread::hardware_concurrency();
    const std::size_t max_threads = hw == 0 ? 1 : std::min<std::size_t>(hw, 24);
    const std::size_t needed = work_items / min_per_worker;
    return std::max<std::size_t>(1, std::min(max_threads, needed));
}

}  // namespace

UnitG1Affine g1_msm(const std::vector<UnitG1Affine>& points,
                    const std::vector<UnitFr>& scalars) {
    if (points.size() != scalars.size()) {
        throw UnitProofError("ERR_BOUNDS", "g1_msm length mismatch");
    }
    const std::size_t n = points.size();
    if (n == 0) return g1_infinity();
    if (n < 256) {
        return g1_msm_range(points.data(), scalars.data(), n);
    }

    // Window-parallel signed Pippenger MSM (Booth/signed digits in [-2^(c-1), 2^(c-1)]).
    unsigned c = 8;
    if (n >= 1024) c = 10;
    if (n >= 4096) c = 11;
    if (n >= 16384) c = 12;
    const std::size_t half = static_cast<std::size_t>(1) << (c - 1);
    const int half_i = static_cast<int>(half);
    const int base_i = 1 << c;
    const unsigned num_windows = (256U + c - 1U) / c;

    const unsigned hw = std::thread::hardware_concurrency();
    const std::size_t max_threads = hw == 0 ? 1 : std::min<std::size_t>(hw, 32);
    const std::size_t prep_threads =
        std::max<std::size_t>(1, std::min<std::size_t>(max_threads, n / 512));

    std::vector<U384> px(n), py(n), neg_py(n);
    std::vector<std::uint8_t> active(n, 0);
    std::vector<std::int16_t> digits(n * num_windows, 0);

    auto prep_chunk = [&](std::size_t begin, std::size_t end) {
        for (std::size_t i = begin; i < end; ++i) {
            if (!fr_is_canonical(scalars[i])) {
                throw UnitProofError("ERR_NONCANONICAL_FR",
                                     "non-canonical Fr scalar in g1_msm");
            }
            if (points[i].infinity) continue;
            const U256 sc = fr_to_u256(scalars[i]);
            if (limbs_is_zero(sc)) continue;
            px[i] = fp_to_mont(fp_to_u384(points[i].x));
            py[i] = fp_to_mont(fp_to_u384(points[i].y));
            neg_py[i] = fp_mont_neg(py[i]);
            active[i] = 1;
            int carry = 0;
            std::int16_t* row = digits.data() + i * num_windows;
            for (unsigned w = 0; w < num_windows; ++w) {
                const unsigned bit_off = w * c;
                const unsigned width =
                    (bit_off < 256U) ? std::min<unsigned>(c, 256U - bit_off) : 0U;
                int val = (width > 0U ? static_cast<int>(extract_window(sc, bit_off, width)) : 0) +
                          carry;
                if (val >= half_i && (w + 1U) < num_windows) {
                    val -= base_i;
                    carry = 1;
                } else {
                    if (val > half_i) {
                        throw UnitProofError("ERR_NONCANONICAL_FR",
                                             "scalar exceeds canonical Fr range in g1_msm");
                    }
                    carry = 0;
                }
                row[w] = static_cast<std::int16_t>(val);
            }
        }
    };

    PersistentCpuPool& pool = PersistentCpuPool::instance();
    if (prep_threads <= 1) {
        prep_chunk(0, n);
    } else {
        const std::size_t chunks = std::min(pool.max_parallelism(), prep_threads);
        pool.parallel_for(chunks, [&](std::size_t t) {
            const std::size_t b = (n * t) / chunks;
            const std::size_t e = (n * (t + 1U)) / chunks;
            prep_chunk(b, e);
        });
    }

    std::vector<JacMont> win_sums(num_windows, jac_inf());
    const std::size_t win_threads =
        std::max<std::size_t>(1, std::min<std::size_t>(pool.max_parallelism(), num_windows));
    auto run_windows = [&](unsigned w_begin, unsigned w_end) {
        std::vector<JacMont> buckets(half);
        for (unsigned w = w_begin; w < w_end; ++w) {
            std::fill(buckets.begin(), buckets.end(), jac_inf());
            for (std::size_t i = 0; i < n; ++i) {
                if (!active[i]) continue;
                const int d = static_cast<int>(digits[i * num_windows + w]);
                if (d > 0) {
                    buckets[static_cast<std::size_t>(d - 1)] =
                        jac_add_mixed(buckets[static_cast<std::size_t>(d - 1)], px[i], py[i]);
                } else if (d < 0) {
                    buckets[static_cast<std::size_t>(-d - 1)] =
                        jac_add_mixed(buckets[static_cast<std::size_t>(-d - 1)], px[i], neg_py[i]);
                }
            }
            JacMont running = jac_inf();
            JacMont wsum = jac_inf();
            for (std::size_t b = half; b > 0; --b) {
                if (!jac_is_inf(buckets[b - 1])) {
                    running = jac_add(running, buckets[b - 1]);
                }
                if (!jac_is_inf(running)) {
                    wsum = jac_add(wsum, running);
                }
            }
            win_sums[w] = wsum;
        }
    };

    if (win_threads <= 1) {
        run_windows(0, num_windows);
    } else {
        pool.parallel_for(win_threads, [&](std::size_t t) {
            const unsigned wb = static_cast<unsigned>((num_windows * t) / win_threads);
            const unsigned we = static_cast<unsigned>((num_windows * (t + 1U)) / win_threads);
            run_windows(wb, we);
        });
    }

    JacMont total = jac_inf();
    for (unsigned w = num_windows; w > 0; --w) {
        if (w < num_windows && !jac_is_inf(total)) {
            for (unsigned d = 0; d < c; ++d) total = jac_double(total);
        }
        total = jac_add(total, win_sums[w - 1]);
    }
    return jac_to_affine(total);
}

void g1_add_scaled_base_batch(std::vector<UnitG1Affine>& pts,
                              const UnitG1Affine& base,
                              const std::vector<UnitFr>& scalars) {
    if (pts.size() != scalars.size()) {
        throw UnitProofError("ERR_BOUNDS",
                             "g1_add_scaled_base_batch points/scalars size mismatch");
    }
    g1_validate_or_throw(base);
    const std::size_t n = pts.size();
    for (std::size_t i = 0; i < n; ++i) {
        if (!fr_is_canonical(scalars[i])) {
            throw UnitProofError("ERR_NONCANONICAL_FR",
                                 "non-canonical blinder scalar in g1_add_scaled_base_batch");
        }
    }
    if (n == 0U || base.infinity) return;

    // Use cached 8-bit comb table for suite-1 U_ipa / H_blind (32 mixed adds,
    // zero doublings); fall back to per-call 4-bit window table for other bases.
    const FixedBase8Table* fixed_tbl = nullptr;
    {
        const Suite1FixedTables& ft = suite1_fixed_tables();
        if (base == ft.u_tbl.base) {
            fixed_tbl = &ft.u_tbl;
        } else if (base == ft.h_tbl.base) {
            fixed_tbl = &ft.h_tbl;
        }
    }

    U384 tbl_x[16]{};
    U384 tbl_y[16]{};
    if (fixed_tbl == nullptr) {
        // Precompute affine Montgomery table for [1..15] * base once (1 batch inv).
        JacMont tbl_j[16];
        tbl_j[0] = jac_inf();
        tbl_j[1] = affine_to_jac(base);
        for (int i = 2; i < 16; ++i) {
            tbl_j[i] = (i & 1) ? jac_add(tbl_j[i - 1], tbl_j[1]) : jac_double(tbl_j[i >> 1]);
        }
        U384 prefix[16];
        U384 prod = kFpR;
        for (int i = 1; i < 16; ++i) {
            prod = fp_mont_mul(prod, tbl_j[i].z);
            prefix[i] = prod;
        }
        U384 inv_acc = fp_mont_inv(prod);
        for (int i = 15; i >= 1; --i) {
            const U384 z_inv = (i > 1) ? fp_mont_mul(prefix[i - 1], inv_acc) : inv_acc;
            inv_acc = fp_mont_mul(inv_acc, tbl_j[i].z);
            const U384 z2 = fp_mont_sqr(z_inv);
            const U384 z3 = fp_mont_mul(z2, z_inv);
            tbl_x[i] = fp_mont_mul(tbl_j[i].x, z2);
            tbl_y[i] = fp_mont_mul(tbl_j[i].y, z3);
        }
    }

    auto mul_base_fast = [&](const U256& s) noexcept -> JacMont {
        if (limbs_is_zero(s)) return jac_inf();
        if (fixed_tbl != nullptr) return fixed_tbl->mul_jac(s);
        JacMont acc = jac_inf();
        bool started = false;
        for (int limb = 3; limb >= 0; --limb) {
            const u64 w = s[limb];
            for (int shift = 60; shift >= 0; shift -= 4) {
                const unsigned nib = static_cast<unsigned>((w >> shift) & 0xFULL);
                if (!started) {
                    if (nib != 0U) {
                        acc = JacMont{tbl_x[nib], tbl_y[nib], kFpR};
                        started = true;
                    }
                } else {
                    acc = jac_double(acc);
                    acc = jac_double(acc);
                    acc = jac_double(acc);
                    acc = jac_double(acc);
                    if (nib != 0U) {
                        acc = jac_add_mixed(acc, tbl_x[nib], tbl_y[nib]);
                    }
                }
            }
        }
        return acc;
    };

    auto run_chunk = [&](std::size_t begin, std::size_t end) {
        const std::size_t len = end - begin;
        std::vector<std::size_t> fin_idx;
        std::vector<JacMont> fin_jac;
        std::vector<U384> prefix;
        fin_idx.reserve(len);
        fin_jac.reserve(len);
        prefix.reserve(len);
        U384 prod = kFpR;
        for (std::size_t i = begin; i < end; ++i) {
            const U256 su = fr_to_u256(scalars[i]);
            if (limbs_is_zero(su)) continue;
            const JacMont term = mul_base_fast(su);
            JacMont sum{};
            if (pts[i].infinity) {
                sum = term;
            } else {
                const U384 px = fp_to_mont(fp_to_u384(pts[i].x));
                const U384 py = fp_to_mont(fp_to_u384(pts[i].y));
                sum = jac_add_mixed(term, px, py);
            }
            if (jac_is_inf(sum)) {
                pts[i] = g1_infinity();
            } else {
                fin_idx.push_back(i);
                fin_jac.push_back(sum);
                prod = fp_mont_mul(prod, sum.z);
                prefix.push_back(prod);
            }
        }
        const std::size_t n_fin = fin_idx.size();
        if (n_fin == 0U) return;
        U384 inv_acc = fp_mont_inv(prod);
        for (std::size_t k = n_fin; k > 0U; --k) {
            const std::size_t j = k - 1U;
            const U384 z_inv = (j > 0U) ? fp_mont_mul(prefix[j - 1U], inv_acc) : inv_acc;
            inv_acc = fp_mont_mul(inv_acc, fin_jac[j].z);
            const U384 z2 = fp_mont_sqr(z_inv);
            const U384 z3 = fp_mont_mul(z2, z_inv);
            const U384 ax = fp_from_mont(fp_mont_mul(fin_jac[j].x, z2));
            const U384 ay = fp_from_mont(fp_mont_mul(fin_jac[j].y, z3));
            pts[fin_idx[j]] = UnitG1Affine{u384_to_fp(ax), u384_to_fp(ay), false};
        }
    };

    if (n < 4U) {
        run_chunk(0U, n);
        return;
    }
    PersistentCpuPool& pool = PersistentCpuPool::instance();
    const std::size_t chunks = std::min(pool.max_parallelism(), n);
    pool.parallel_for(chunks, [&](std::size_t t) {
        const std::size_t b = (n * t) / chunks;
        const std::size_t e = (n * (t + 1U)) / chunks;
        run_chunk(b, e);
    });
}

// ---- Safe generator derivation (sha256-tai-cofactor-v1) ----

UnitG1Affine derive_safe_generator(std::uint16_t suite_id,
                                   const std::string& family_tag,
                                   std::uint64_t index,
                                   std::uint32_t* hit_counter) {
    if (suite_id != kGeneratorSuiteSha256TaiCofactorV1) {
        throw UnitProofError("ERR_UNSUPPORTED_GENERATOR_SUITE",
                             "unsupported generator_suite_id=" +
                                 std::to_string(suite_id));
    }
    if (family_tag.empty() || family_tag.size() > 128) {
        throw UnitProofError("ERR_BOUNDS",
                             "safe generator family_tag length out of range");
    }
    std::string prefix = "VeriLoRA-G1-Gen-v1|";
    prefix += family_tag;
    prefix.push_back('|');
    append_u64_le(prefix, index);
    prefix.push_back('|');

    for (std::uint32_t c = 0; c < kGeneratorMaxRetries; ++c) {
        std::string base = prefix;
        append_u32_le(base, c);
        std::string in0 = base;
        in0 += "|0";
        std::string in1 = base;
        in1 += "|1";
        const verilora_sha256::Digest d0 = verilora_sha256::hash(in0);
        const verilora_sha256::Digest d1 = verilora_sha256::hash(in1);
        std::uint8_t wide[64];
        std::memcpy(wide, d0.data(), 32);
        std::memcpy(wide + 32, d1.data(), 32);

        const UnitFp x = fp_from_wide_be64(wide);
        const U384 xm = fp_to_mont(fp_to_u384(x));
        const U384 rhs_m = fp_mont_add(fp_mont_mul(fp_mont_sqr(xm), xm), kFpFourMont);
        if (limbs_is_zero(rhs_m)) continue;

        // Since p == 3 (mod 4), y0 = rhs^{(p+1)/4} satisfies y0^2 == rhs iff rhs^{(p-1)/2} == 1.
        const U384 y0_m = mont_pow(rhs_m, kFpSqrtExp, kFpR, kFpMod, kFpInv64);
        if (fp_mont_sqr(y0_m) != rhs_m) continue;

        const U384 y0_std = fp_from_mont(y0_m);
        const U384 neg_y0_std = field_neg(y0_std, kFpMod);
        const U384 y_std = limbs_lt(y0_std, neg_y0_std) ? y0_std : neg_y0_std;
        const U384 y_m = fp_to_mont(y_std);

        const JacMont candidate{xm, y_m, kFpR};
        const JacMont cleared = jac_mul_u128(candidate, kCofactorH1);
        if (jac_is_inf(cleared)) continue;

        const UnitG1Affine result = jac_to_affine(cleared);
        g1_validate_or_throw(result);
        if (hit_counter) *hit_counter = c;
        return result;
    }

    throw UnitProofError("ERR_GENERATOR_DERIVATION",
                         "retry counter exhausted for " + family_tag + "[" +
                             std::to_string(index) + "]");
}

std::vector<UnitG1Affine> derive_safe_generators_range(
    std::uint16_t suite_id,
    const std::string& family_tag,
    std::uint64_t start_index,
    std::size_t count) {
    if (suite_id != kGeneratorSuiteSha256TaiCofactorV1) {
        throw UnitProofError("ERR_UNSUPPORTED_GENERATOR_SUITE",
                             "unsupported generator_suite_id=" +
                                 std::to_string(suite_id));
    }
    if (family_tag.empty() || family_tag.size() > 128) {
        throw UnitProofError("ERR_BOUNDS", "invalid generator family tag length");
    }
    if (count > 0 &&
        start_index > std::numeric_limits<std::uint64_t>::max() -
                          static_cast<std::uint64_t>(count - 1)) {
        throw UnitProofError("ERR_BOUNDS",
                             "safe generator index range overflows uint64");
    }
    std::vector<UnitG1Affine> out(count);
    if (count == 0) return out;
    const std::size_t threads = worker_count_for(count, 32);
    if (threads <= 1) {
        for (std::size_t i = 0; i < count; ++i) {
            out[i] = derive_safe_generator(
                suite_id, family_tag,
                start_index + static_cast<std::uint64_t>(i));
        }
        return out;
    }

    PersistentCpuPool& pool = PersistentCpuPool::instance();
    const std::size_t chunks = std::min(pool.max_parallelism(), threads);
    pool.parallel_for(chunks, [&](std::size_t t) {
        const std::size_t begin = (count * t) / chunks;
        const std::size_t end = (count * (t + 1U)) / chunks;
        for (std::size_t i = begin; i < end; ++i) {
            out[i] = derive_safe_generator(
                suite_id, family_tag,
                start_index + static_cast<std::uint64_t>(i));
        }
    });
    return out;
}

std::vector<UnitG1Affine> derive_safe_generators(std::uint16_t suite_id,
                                                 const std::string& family_tag,
                                                 std::size_t count) {
    return derive_safe_generators_range(suite_id, family_tag, 0ULL, count);
}

}  // namespace verilora_unit
