#include "unit-bls12-381.hpp"

#include "sha256.hpp"

#include <algorithm>
#include <condition_variable>
#include <cstring>
#include <exception>
#include <limits>
#include <mutex>
#include <system_error>
#include <thread>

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
    u64 borrow = 0;
    for (std::size_t i = 0; i < N; ++i) {
        const u128 lhs = static_cast<u128>(a[i]);
        const u128 rhs = static_cast<u128>(b[i]) + borrow;
        if (lhs >= rhs) {
            out[i] = static_cast<u64>(lhs - rhs);
            borrow = 0;
        } else {
            out[i] = static_cast<u64>((static_cast<u128>(1) << 64) + lhs - rhs);
            borrow = 1;
        }
    }
    borrow_out = borrow;
    return out;
}

template <std::size_t N>
inline std::array<u64, N> field_add(const std::array<u64, N>& a,
                                    const std::array<u64, N>& b,
                                    const std::array<u64, N>& mod) noexcept {
    std::array<u64, N> sum{};
    u64 carry = 0;
    for (std::size_t i = 0; i < N; ++i) {
        const u128 t = static_cast<u128>(a[i]) + b[i] + carry;
        sum[i] = static_cast<u64>(t);
        carry = static_cast<u64>(t >> 64);
    }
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
        u64 carry = 0;
        for (std::size_t i = 0; i < N; ++i) {
            const u128 t = static_cast<u128>(diff[i]) + mod[i] + carry;
            diff[i] = static_cast<u64>(t);
            carry = static_cast<u64>(t >> 64);
        }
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
    return mont_mul(a, kFrR2, kFrMod, kFrInv64);
}

inline U256 fr_from_mont(const U256& a) noexcept {
    constexpr U256 kOne = {{1ULL, 0ULL, 0ULL, 0ULL}};
    return mont_mul(a, kOne, kFrMod, kFrInv64);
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
    return mont_mul(a, b, kFpMod, kFpInv64);
}

// Specialized 6-limb BLS12-381 Fp Montgomery squaring (21 + 36 = 57 muls vs 72 in mont_mul).
inline U384 fp_mont_sqr(const U384& a) noexcept {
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
    const U384 xb = fp_mont_add(p.x, b);
    U384 d = fp_mont_sub(fp_mont_sub(fp_mont_sqr(xb), a), c);
    d = fp_mont_double(d);
    const U384 e = fp_mont_add(fp_mont_double(a), a);
    const U384 f = fp_mont_sqr(e);
    JacMont out{};
    out.x = fp_mont_sub(fp_mont_sub(f, d), d);
    c = fp_mont_double(fp_mont_double(fp_mont_double(c)));
    out.y = fp_mont_sub(fp_mont_mul(fp_mont_sub(d, out.x), e), c);
    out.z = fp_mont_double(fp_mont_mul(p.y, p.z));
    return out;
}

// Short Weierstrass Jacobian addition (add-2007-bl).
inline JacMont jac_add(const JacMont& a, const JacMont& b) noexcept {
    if (jac_is_inf(a)) return b;
    if (jac_is_inf(b)) return a;
    const U384 z1z1 = fp_mont_sqr(a.z);
    const U384 z2z2 = fp_mont_sqr(b.z);
    const U384 u1 = fp_mont_mul(a.x, z2z2);
    const U384 u2 = fp_mont_mul(b.x, z1z1);
    U384 s1 = fp_mont_mul(fp_mont_mul(a.y, b.z), z2z2);
    const U384 s2 = fp_mont_mul(fp_mont_mul(b.y, a.z), z1z1);
    if (u1 == u2) {
        if (s1 == s2) return jac_double(a);
        return jac_inf();
    }
    const U384 h = fp_mont_sub(u2, u1);
    const U384 i = fp_mont_sqr(fp_mont_double(h));
    const U384 j = fp_mont_mul(h, i);
    const U384 r_v = fp_mont_double(fp_mont_sub(s2, s1));
    const U384 v = fp_mont_mul(u1, i);
    JacMont out{};
    out.x = fp_mont_sub(fp_mont_sub(fp_mont_sub(fp_mont_sqr(r_v), j), v), v);
    s1 = fp_mont_double(fp_mont_mul(s1, j));
    out.y = fp_mont_sub(fp_mont_mul(fp_mont_sub(v, out.x), r_v), s1);
    const U384 zsum = fp_mont_add(a.z, b.z);
    out.z = fp_mont_mul(fp_mont_sub(fp_mont_sub(fp_mont_sqr(zsum), z1z1), z2z2), h);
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
    const U384 hh = fp_mont_sqr(h);
    const U384 i = fp_mont_double(fp_mont_double(hh));
    const U384 j = fp_mont_mul(h, i);
    const U384 r_v = fp_mont_double(fp_mont_sub(s2, a.y));
    const U384 v = fp_mont_mul(a.x, i);
    JacMont out{};
    out.x = fp_mont_sub(fp_mont_sub(fp_mont_sub(fp_mont_sqr(r_v), j), v), v);
    const U384 y1j = fp_mont_double(fp_mont_mul(a.y, j));
    out.y = fp_mont_sub(fp_mont_mul(fp_mont_sub(v, out.x), r_v), y1j);
    const U384 zh = fp_mont_add(a.z, h);
    out.z = fp_mont_sub(fp_mont_sub(fp_mont_sqr(zh), z1z1), hh);
    return out;
}

inline JacMont jac_mul_u64(const JacMont& base, u64 scalar) noexcept {
    if (jac_is_inf(base) || scalar == 0) return jac_inf();
    JacMont acc = jac_inf();
    for (int bit = 63; bit >= 0; --bit) {
        acc = jac_double(acc);
        if ((scalar >> bit) & 1ULL) acc = jac_add(acc, base);
    }
    return acc;
}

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
            mont_mul(acc_mont, kFrB128Mont, kFrMod, kFrInv64),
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
    const U256 am = fr_to_mont(fr_to_u256(a));
    const U256 bm = fr_to_mont(fr_to_u256(b));
    return u256_to_fr(fr_from_mont(mont_mul(am, bm, kFrMod, kFrInv64)));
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
    const U384 bm = fp_to_mont(fp_to_u384(b));
    return u384_to_fp(fp_from_mont(fp_mont_mul(am, bm)));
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

bool g1_is_in_subgroup(const UnitG1Affine& point) noexcept {
    if (point.infinity) return fp_is_zero(point.x) && fp_is_zero(point.y);
    if (!g1_is_on_curve(point)) return false;
    // Endomorphism prime-order subgroup check (VLUNIT v1.0 Section 2.2):
    // [-x0^2] P == (beta_endo * x, y) using full-curve mul by |x0| twice + neg.
    const JacMont p_jac = affine_to_jac(point);
    const JacMont q1 = jac_mul_u64(p_jac, kAbsX0);
    const JacMont q2 = jac_mul_u64(q1, kAbsX0);
    const JacMont neg_x0_sq_p = jac_neg(q2);
    const JacMont psi_p{fp_mont_mul(p_jac.x, kFpBetaEndoMont), p_jac.y, kFpR};
    return jac_equal(neg_x0_sq_p, psi_p);
}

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
    if (!g1_is_on_curve(point)) {
        throw UnitProofError("ERR_POINT_NOT_ON_CURVE",
                             "G1 point does not satisfy y^2 = x^3 + 4");
    }
    if (!g1_is_in_subgroup(point)) {
        throw UnitProofError("ERR_POINT_NOT_IN_SUBGROUP",
                             "G1 point failed prime-order subgroup check");
    }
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
    const unsigned hw = std::thread::hardware_concurrency();
    const std::size_t max_threads = hw == 0 ? 1 : std::min<std::size_t>(hw, 32);
    const std::size_t threads =
        (count < 128) ? 1 : std::max<std::size_t>(1, std::min(max_threads, count / 64));
    if (threads <= 1) {
        for (std::size_t i = 0; i < count; ++i) {
            out[i] = g1_from_bytes_aff96(bytes + i * 96U);
        }
        return out;
    }

    std::vector<std::exception_ptr> errors(threads);
    {
        struct AffBatchJoiner {
            std::vector<std::thread> ths;
            ~AffBatchJoiner() noexcept {
                for (std::thread& th : ths) {
                    if (th.joinable()) th.join();
                }
            }
        } pool;
        pool.ths.reserve(threads);
        for (std::size_t t = 0; t < threads; ++t) {
            const std::size_t begin = (count * t) / threads;
            const std::size_t end = (count * (t + 1)) / threads;
            auto task = [&, t, begin, end]() {
                try {
                    for (std::size_t i = begin; i < end; ++i) {
                        out[i] = g1_from_bytes_aff96(bytes + i * 96U);
                    }
                } catch (...) {
                    errors[t] = std::current_exception();
                }
            };
            try {
                pool.ths.emplace_back(task);
            } catch (const std::system_error&) {
                task();
            }
        }
    }
    for (std::exception_ptr& err : errors) {
        if (err) std::rethrow_exception(err);
    }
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

std::vector<UnitG1Affine> g1_batch_from_mont_jacobian_checked(
    const std::vector<UnitMontJacobian>& points) {
    const std::size_t count = points.size();
    std::vector<UnitG1Affine> out(count);
    if (count == 0) return out;
    const unsigned hw = std::thread::hardware_concurrency();
    const std::size_t max_threads = hw == 0 ? 1 : std::min<std::size_t>(hw, 32);
    const std::size_t threads =
        (count < 128) ? 1 : std::max<std::size_t>(1, std::min(max_threads, count / 64));
    if (threads <= 1) {
        for (std::size_t i = 0; i < count; ++i) {
            out[i] = g1_from_mont_jacobian_checked(
                points[i].x.data(), points[i].y.data(), points[i].z.data());
        }
        return out;
    }

    std::vector<std::exception_ptr> errors(threads);
    {
        struct BatchJoiner {
            std::vector<std::thread> ths;
            ~BatchJoiner() noexcept {
                for (std::thread& th : ths) {
                    if (th.joinable()) th.join();
                }
            }
        } pool;
        pool.ths.reserve(threads);
        for (std::size_t t = 0; t < threads; ++t) {
            const std::size_t begin = (count * t) / threads;
            const std::size_t end = (count * (t + 1)) / threads;
            auto task = [&, t, begin, end]() {
                try {
                    for (std::size_t i = begin; i < end; ++i) {
                        out[i] = g1_from_mont_jacobian_checked(
                            points[i].x.data(), points[i].y.data(),
                            points[i].z.data());
                    }
                } catch (...) {
                    errors[t] = std::current_exception();
                }
            };
            try {
                pool.ths.emplace_back(task);
            } catch (const std::system_error&) {
                task();
            }
        }
    }
    for (std::exception_ptr& err : errors) {
        if (err) std::rethrow_exception(err);
    }
    return out;
}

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

    const U384 four_m = fp_mont_double(fp_mont_double(kFpR));
    JacMont acc = jac_inf();
    for (std::size_t w = count; w > 0U; --w) {
        if (w < count && !jac_is_inf(acc)) {
            for (unsigned d = 0U; d < window_bits; ++d) {
                acc = jac_double(acc);
            }
        }
        const UnitMontJacobian& cur_in = windows[w - 1U];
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
                continue;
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
        const U384 rhs = fp_mont_add(x3, fp_mont_mul(four_m, z6));
        if (lhs != rhs) {
            throw UnitProofError(
                "ERR_POINT_NOT_ON_CURVE",
                "Montgomery Jacobian window point is not on G1 curve");
        }
        acc = jac_add(acc, JacMont{xu, yu, zu});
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
                                        const U256& scalar_u256) {
    if (window_bits != 3U) {
        throw UnitProofError("ERR_BOUNDS",
                             "g1_combine_ipa_lr_checked requires window_bits == 3");
    }
    if (count < 85U) {
        throw UnitProofError("ERR_BOUNDS",
                             "g1_combine_ipa_lr_checked requires count >= 85 (255-bit Fr)");
    }
    if (!windows) {
        throw UnitProofError("ERR_BOUNDS",
                             "g1_combine_ipa_lr_checked null windows pointer");
    }
    const U384 four_m = kFpFourMont;
    const bool use_uprime = tbl.valid && !limbs_is_zero(scalar_u256);
    JacMont acc = jac_inf();
    for (std::size_t w = count; w > 0U; --w) {
        if (w < count && !jac_is_inf(acc)) {
            acc = jac_double(acc);
            acc = jac_double(acc);
            acc = jac_double(acc);
        }
        const std::size_t idx = w - 1U;
        const UnitMontJacobian& cur_in = windows[idx];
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
            if (!(limbs_is_zero(xu) && yu == kFpR)) {
                throw UnitProofError(
                    "ERR_POINT_NOT_ON_CURVE",
                    "non-canonical Jacobian infinity representation");
            }
        } else {
            const U384 lhs = fp_mont_sqr(yu);
            const U384 x2 = fp_mont_sqr(xu);
            const U384 x3 = fp_mont_mul(x2, xu);
            const U384 z2 = fp_mont_sqr(zu);
            const U384 z4 = fp_mont_sqr(z2);
            const U384 z6 = fp_mont_mul(z4, z2);
            const U384 rhs = fp_mont_add(x3, fp_mont_mul(four_m, z6));
            if (lhs != rhs) {
                throw UnitProofError(
                    "ERR_POINT_NOT_ON_CURVE",
                    "Montgomery Jacobian window point is not on G1 curve");
            }
            acc = jac_add(acc, JacMont{xu, yu, zu});
        }
        if (use_uprime) {
            const unsigned bit_off = static_cast<unsigned>(idx * 3U);
            if (bit_off < 256U) {
                const unsigned width = std::min<unsigned>(3U, 256U - bit_off);
                const std::uint32_t digit = extract_window(scalar_u256, bit_off, width);
                if (digit != 0U) {
                    acc = jac_add_mixed(acc, tbl.x_mont[digit - 1U], tbl.y_mont[digit - 1U]);
                }
            }
        }
    }
    return acc;
}

class DualCombineHelper {
   public:
    DualCombineHelper() = default;
    ~DualCombineHelper() noexcept {
        std::unique_lock<std::mutex> lk(mu_);
        if (!started_) return;
        stop_ = true;
        lk.unlock();
        cv_start_.notify_one();
        if (th_.joinable()) th_.join();
    }

    void run_pair(const UnitMontJacobian* win_l,
                  const UnitMontJacobian* win_r,
                  std::size_t count,
                  unsigned window_bits,
                  const UnitIpaUPrimeTable& tbl,
                  const U256& c_l,
                  const U256& c_r,
                  JacMont& acc_l_out,
                  JacMont& acc_r_out) {
        // Serialize concurrent callers across the full handoff + wait cycle so
        // no second caller can overwrite job slots or consume another's result.
        std::lock_guard<std::mutex> call_lk(call_mu_);
        std::unique_lock<std::mutex> lk(mu_);
        if (!started_ && !spawn_failed_) {
            try {
                th_ = std::thread([this]() { worker_loop(); });
                started_ = true;
            } catch (const std::system_error&) {
                spawn_failed_ = true;
            }
        }
        if (!started_) {
            lk.unlock();
            acc_l_out = combine_windows_with_uprime_jac(win_l, count, window_bits, tbl, c_l);
            acc_r_out = combine_windows_with_uprime_jac(win_r, count, window_bits, tbl, c_r);
            return;
        }
        job_win_ = win_r;
        job_count_ = count;
        job_wbits_ = window_bits;
        job_tbl_ = &tbl;
        job_sc_ = c_r;
        job_err_ = nullptr;
        job_done_ = false;
        job_ready_ = true;
        lk.unlock();
        cv_start_.notify_one();

        std::exception_ptr err_l;
        try {
            acc_l_out = combine_windows_with_uprime_jac(win_l, count, window_bits, tbl, c_l);
        } catch (...) {
            err_l = std::current_exception();
        }

        lk.lock();
        cv_done_.wait(lk, [this]() { return job_done_; });
        acc_r_out = job_res_;
        std::exception_ptr err_r = job_err_;
        lk.unlock();

        if (err_l) std::rethrow_exception(err_l);
        if (err_r) std::rethrow_exception(err_r);
    }

   private:
    void worker_loop() {
        std::unique_lock<std::mutex> lk(mu_);
        for (;;) {
            cv_start_.wait(lk, [this]() { return stop_ || job_ready_; });
            if (stop_) return;
            job_ready_ = false;
            const UnitMontJacobian* w = job_win_;
            const std::size_t cnt = job_count_;
            const unsigned wb = job_wbits_;
            const UnitIpaUPrimeTable* tbl = job_tbl_;
            const U256 sc = job_sc_;
            lk.unlock();

            JacMont res{};
            std::exception_ptr err;
            try {
                res = combine_windows_with_uprime_jac(w, cnt, wb, *tbl, sc);
            } catch (...) {
                err = std::current_exception();
            }

            lk.lock();
            job_res_ = res;
            job_err_ = err;
            job_done_ = true;
            lk.unlock();
            cv_done_.notify_one();
            lk.lock();
        }
    }

    std::mutex call_mu_;
    std::mutex mu_;
    std::condition_variable cv_start_;
    std::condition_variable cv_done_;
    std::thread th_;
    bool started_ = false;
    bool spawn_failed_ = false;
    bool stop_ = false;
    bool job_ready_ = false;
    bool job_done_ = false;
    const UnitMontJacobian* job_win_ = nullptr;
    std::size_t job_count_ = 0;
    unsigned job_wbits_ = 0;
    const UnitIpaUPrimeTable* job_tbl_ = nullptr;
    U256 job_sc_{};
    JacMont job_res_{};
    std::exception_ptr job_err_{};
};

}  // namespace

UnitIpaUPrimeTable g1_build_ipa_uprime_table(const UnitG1Affine& u_prime) {
    g1_validate_or_throw(u_prime);
    UnitIpaUPrimeTable tbl{};
    if (u_prime.infinity) return tbl;
    const JacMont base = affine_to_jac(u_prime);
    JacMont pts[7];
    pts[0] = base;
    pts[1] = jac_double(base);
    for (int i = 2; i < 7; ++i) {
        pts[i] = jac_add_mixed(pts[i - 1], base.x, base.y);
    }
    // Batch invert Z coordinates of pts[1..6] with 1 fp_mont_inv!
    tbl.x_mont[0] = base.x;
    tbl.y_mont[0] = base.y;
    U384 prefix[6];
    U384 prod = kFpR;
    for (int i = 0; i < 6; ++i) {
        prod = fp_mont_mul(prod, pts[i + 1].z);
        prefix[i] = prod;
    }
    U384 inv_acc = fp_mont_inv(prod);
    for (int i = 5; i >= 0; --i) {
        const U384 z_inv = (i > 0) ? fp_mont_mul(prefix[i - 1], inv_acc) : inv_acc;
        inv_acc = fp_mont_mul(inv_acc, pts[i + 1].z);
        const U384 z_inv2 = fp_mont_sqr(z_inv);
        const U384 z_inv3 = fp_mont_mul(z_inv2, z_inv);
        tbl.x_mont[i + 1] = fp_mont_mul(pts[i + 1].x, z_inv2);
        tbl.y_mont[i + 1] = fp_mont_mul(pts[i + 1].y, z_inv3);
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
                               UnitG1Affine& R_out) {
    if (!fr_is_canonical(c_l) || !fr_is_canonical(c_r)) {
        throw UnitProofError("ERR_NONCANONICAL_FR",
                             "non-canonical Fr scalar in g1_combine_ipa_lr_checked");
    }
    static DualCombineHelper helper;
    JacMont acc_l{}, acc_r{};
    helper.run_pair(win_l, win_r, count, window_bits, uprime_tbl,
                    fr_to_u256(c_l), fr_to_u256(c_r), acc_l, acc_r);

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
    g1_validate_or_throw(L_out);
    g1_validate_or_throw(R_out);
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

UnitG1Affine g1_mul(const UnitG1Affine& a, const UnitFr& scalar) noexcept {
    if (a.infinity || fr_is_zero(scalar)) return g1_infinity();
    return jac_to_affine(jac_mul_fr(affine_to_jac(a), fr_to_u256(scalar)));
}

namespace {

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
    if (n <= 16) {
        JacMont acc = jac_inf();
        for (std::size_t i = 0; i < n; ++i) {
            if (!points[i].infinity && !fr_is_zero(scalars[i])) {
                acc = jac_add(acc, jac_mul_fr(affine_to_jac(points[i]),
                                              fr_to_u256(scalars[i])));
            }
        }
        return jac_to_affine(acc);
    }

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
    const std::size_t max_threads = hw == 0 ? 1 : std::min<std::size_t>(hw, 32);
    const std::size_t needed = work_items / min_per_worker;
    return std::max<std::size_t>(1, std::min(max_threads, needed));
}

struct ThreadPoolJoiner {
    std::vector<std::thread> threads;
    ~ThreadPoolJoiner() noexcept {
        for (std::thread& th : threads) {
            if (th.joinable()) th.join();
        }
    }
};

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

    if (prep_threads <= 1) {
        prep_chunk(0, n);
    } else {
        std::vector<std::exception_ptr> errs(prep_threads);
        {
            ThreadPoolJoiner pool;
            pool.threads.reserve(prep_threads);
            for (std::size_t t = 0; t < prep_threads; ++t) {
                const std::size_t b = (n * t) / prep_threads;
                const std::size_t e = (n * (t + 1)) / prep_threads;
                auto fn = [&, t, b, e]() {
                    try {
                        prep_chunk(b, e);
                    } catch (...) {
                        errs[t] = std::current_exception();
                    }
                };
                try {
                    pool.threads.emplace_back(fn);
                } catch (const std::system_error&) {
                    fn();
                }
            }
        }
        for (std::exception_ptr& err : errs) {
            if (err) std::rethrow_exception(err);
        }
    }

    std::vector<JacMont> win_sums(num_windows, jac_inf());
    const std::size_t win_threads =
        std::max<std::size_t>(1, std::min<std::size_t>(max_threads, num_windows));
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
        std::vector<std::exception_ptr> errs(win_threads);
        {
            ThreadPoolJoiner pool;
            pool.threads.reserve(win_threads);
            for (std::size_t t = 0; t < win_threads; ++t) {
                const unsigned wb = static_cast<unsigned>((num_windows * t) / win_threads);
                const unsigned we = static_cast<unsigned>((num_windows * (t + 1)) / win_threads);
                auto fn = [&, t, wb, we]() {
                    try {
                        run_windows(wb, we);
                    } catch (...) {
                        errs[t] = std::current_exception();
                    }
                };
                try {
                    pool.threads.emplace_back(fn);
                } catch (const std::system_error&) {
                    fn();
                }
            }
        }
        for (std::exception_ptr& err : errs) {
            if (err) std::rethrow_exception(err);
        }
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

    std::vector<std::exception_ptr> errors(threads);
    {
        ThreadPoolJoiner pool;
        pool.threads.reserve(threads);
        for (std::size_t t = 0; t < threads; ++t) {
            const std::size_t begin = (count * t) / threads;
            const std::size_t end = (count * (t + 1)) / threads;
            auto task = [&, t, begin, end]() {
                try {
                    for (std::size_t i = begin; i < end; ++i) {
                        out[i] = derive_safe_generator(
                            suite_id, family_tag,
                            start_index + static_cast<std::uint64_t>(i));
                    }
                } catch (...) {
                    errors[t] = std::current_exception();
                }
            };
            try {
                pool.threads.emplace_back(task);
            } catch (const std::system_error&) {
                task();
            }
        }
    }
    for (std::exception_ptr& err : errors) {
        if (err) std::rethrow_exception(err);
    }
    return out;
}

std::vector<UnitG1Affine> derive_safe_generators(std::uint16_t suite_id,
                                                 const std::string& family_tag,
                                                 std::size_t count) {
    return derive_safe_generators_range(suite_id, family_tag, 0ULL, count);
}

}  // namespace verilora_unit
