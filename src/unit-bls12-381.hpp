#ifndef VERILORA_UNIT_BLS12_381_HPP
#define VERILORA_UNIT_BLS12_381_HPP

#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace verilora_unit {

class UnitProofError : public std::runtime_error {
 public:
    UnitProofError(std::string code, const std::string& detail)
        : std::runtime_error(code + " " + detail), code_(std::move(code)) {}

    const std::string& code() const noexcept { return code_; }

 private:
    std::string code_;
};

// Canonical little-endian standard integer representation (NON-Montgomery).
struct UnitFr {
    std::array<std::uint32_t, 8> limbs{};

    bool operator==(const UnitFr& other) const noexcept {
        return limbs == other.limbs;
    }
    bool operator!=(const UnitFr& other) const noexcept {
        return limbs != other.limbs;
    }
};

struct UnitFp {
    std::array<std::uint32_t, 12> limbs{};

    bool operator==(const UnitFp& other) const noexcept {
        return limbs == other.limbs;
    }
    bool operator!=(const UnitFp& other) const noexcept {
        return limbs != other.limbs;
    }
};

// Canonical uncompressed standard affine G1 point; (0, 0) encodes infinity.
struct UnitG1Affine {
    UnitFp x{};
    UnitFp y{};
    bool infinity = true;

    bool operator==(const UnitG1Affine& other) const noexcept {
        if (infinity || other.infinity) return infinity && other.infinity;
        return x == other.x && y == other.y;
    }
    bool operator!=(const UnitG1Affine& other) const noexcept {
        return !(*this == other);
    }
};

constexpr std::uint16_t kGeneratorSuiteSha256TaiCofactorV1 = 1;
constexpr std::uint32_t kGeneratorMaxRetries = 1U << 20;

// Fr operations (all inputs/outputs canonical standard integers in [0, r)).
UnitFr fr_zero() noexcept;
UnitFr fr_one() noexcept;
bool fr_is_zero(const UnitFr& a) noexcept;
bool fr_is_canonical(const UnitFr& a) noexcept;
UnitFr fr_from_u64(std::uint64_t value) noexcept;
UnitFr fr_from_i64(std::int64_t value) noexcept;
UnitFr fr_from_bytes_le32(const std::uint8_t bytes[32]);
void fr_to_bytes_le32(const UnitFr& value, std::uint8_t out[32]) noexcept;
UnitFr fr_from_wide_be64(const std::uint8_t bytes[64]) noexcept;
UnitFr fr_add(const UnitFr& a, const UnitFr& b) noexcept;
UnitFr fr_sub(const UnitFr& a, const UnitFr& b) noexcept;
UnitFr fr_neg(const UnitFr& a) noexcept;
UnitFr fr_mul(const UnitFr& a, const UnitFr& b) noexcept;
UnitFr fr_sqr(const UnitFr& a) noexcept;
UnitFr fr_inv(const UnitFr& a);
// MLE of 1/(first+i) in low-bit-first order. Rejects any zero denominator,
// including those at vertices with zero interpolation weight.
UnitFr fr_reciprocal_range_mle(const UnitFr& first, const std::vector<UnitFr>& point);
std::string fr_to_hex(const UnitFr& a);

// Fp operations (all inputs/outputs canonical standard integers in [0, p)).
UnitFp fp_zero() noexcept;
UnitFp fp_one() noexcept;
bool fp_is_zero(const UnitFp& a) noexcept;
bool fp_is_canonical(const UnitFp& a) noexcept;
UnitFp fp_from_bytes_le48(const std::uint8_t bytes[48]);
void fp_to_bytes_le48(const UnitFp& value, std::uint8_t out[48]) noexcept;
UnitFp fp_from_wide_be64(const std::uint8_t bytes[64]) noexcept;
UnitFp fp_add(const UnitFp& a, const UnitFp& b) noexcept;
UnitFp fp_sub(const UnitFp& a, const UnitFp& b) noexcept;
UnitFp fp_neg(const UnitFp& a) noexcept;
UnitFp fp_mul(const UnitFp& a, const UnitFp& b) noexcept;
UnitFp fp_sqr(const UnitFp& a) noexcept;
UnitFp fp_inv(const UnitFp& a);
std::string fp_to_hex(const UnitFp& a);

// Conversion helpers between canonical standard Fp and GPU Montgomery Fp_t limbs.
UnitFp fp_from_mont_limbs(const std::uint32_t mont_limbs[12]);
void fp_to_mont_limbs(const UnitFp& standard, std::uint32_t mont_out[12]) noexcept;

// G1 operations, curve & prime-order subgroup validation.
UnitG1Affine g1_infinity() noexcept;
UnitG1Affine g1_generator() noexcept;
bool g1_is_on_curve(const UnitG1Affine& point) noexcept;
bool g1_is_in_subgroup(const UnitG1Affine& point) noexcept;
void g1_validate_or_throw(const UnitG1Affine& point);
void g1_validate_batch_or_throw(const std::vector<UnitG1Affine>& points);

UnitG1Affine g1_from_bytes_aff96(const std::uint8_t bytes[96]);
void g1_to_bytes_aff96(const UnitG1Affine& point, std::uint8_t out[96]) noexcept;
std::vector<UnitG1Affine> g1_batch_from_bytes_aff96(const std::uint8_t* bytes,
                                                   std::size_t count);

// Validate and convert GPU Montgomery Jacobian (X, Y, Z) to canonical affine G1.
// Rejects non-canonical Fp limbs, malformed Z=0 infinity tuples, off-curve points,
// and non-subgroup points.
UnitG1Affine g1_from_mont_jacobian_checked(const std::uint32_t x[12],
                                            const std::uint32_t y[12],
                                            const std::uint32_t z[12]);

// Typed host-side representation of GPU Montgomery Jacobian (X, Y, Z) limbs.
struct UnitMontJacobian {
    std::array<std::uint32_t, 12> x{};
    std::array<std::uint32_t, 12> y{};
    std::array<std::uint32_t, 12> z{};
};

// Parallel thread-safe batch conversion of Montgomery Jacobian points to
// validated canonical affine G1 points.
std::vector<UnitG1Affine> g1_batch_from_mont_jacobian_checked(
    const std::vector<UnitMontJacobian>& points);

// Validate Montgomery Jacobian window sums (canonical < p limbs, canonical
// infinity representation, and Jacobian curve equation Y^2 == X^3 + 4 Z^6),
// combine MSB-to-LSB via Horner doubling by `window_bits` in [1, 16], and
// validate the resulting affine point for curve + prime-order subgroup.
UnitG1Affine g1_combine_mont_jacobian_windows_checked(
    const UnitMontJacobian* windows,
    std::size_t count,
    unsigned window_bits);

// Precomputed affine Montgomery table for [1..8] * u_prime (and negated y) used
// by `g1_combine_ipa_lr_checked` to fuse `gL_sum + cL * u_prime` and
// `gR_sum + cR * u_prime` into a single Shamir Horner loop per side (supporting
// both unsigned 3-bit and signed 4-bit Booth windows) with parallel L/R
// evaluation, single 2-point batch inversion, and parallel subgroup validation.
struct UnitIpaUPrimeTable {
    bool valid = false;
    std::array<std::array<std::uint64_t, 6>, 8> x_mont{};
    std::array<std::array<std::uint64_t, 6>, 8> y_mont{};
    std::array<std::array<std::uint64_t, 6>, 8> neg_y_mont{};
};

UnitIpaUPrimeTable g1_build_ipa_uprime_table(const UnitG1Affine& u_prime);

void g1_combine_ipa_lr_checked(const UnitMontJacobian* win_l,
                               const UnitMontJacobian* win_r,
                               std::size_t count,
                               unsigned window_bits,
                               const UnitIpaUPrimeTable& uprime_tbl,
                               const UnitFr& c_l,
                               const UnitFr& c_r,
                               UnitG1Affine& L_out,
                               UnitG1Affine& R_out,
                               const UnitIpaUPrimeTable* blind_tbl = nullptr,
                               const UnitFr* b_l = nullptr,
                               const UnitFr* b_r = nullptr);

// Each half of sums contains partial MSMs on shifted bases. With binary_windows,
// entry i has weight 2^i. Otherwise all entries have weight 1.
// Combine with U_ipa and H_blind and validate both outputs before absorption.
void g1_finish_ipa_lr_checked(const UnitMontJacobian* sums, std::size_t per_side,
                              const UnitG1Affine& u, const UnitFr& u_l, const UnitFr& u_r,
                              const UnitG1Affine* h, const UnitFr& h_l, const UnitFr& h_r,
                              UnitG1Affine& l_out, UnitG1Affine& r_out,
                              bool binary_windows = false);

void g1_to_mont_jacobian(const UnitG1Affine& point,
                         std::uint32_t x[12],
                         std::uint32_t y[12],
                         std::uint32_t z[12]) noexcept;

UnitG1Affine g1_neg(const UnitG1Affine& a) noexcept;
UnitG1Affine g1_double(const UnitG1Affine& a) noexcept;
UnitG1Affine g1_add(const UnitG1Affine& a, const UnitG1Affine& b) noexcept;
UnitG1Affine g1_mul(const UnitG1Affine& a, const UnitFr& scalar) noexcept;
UnitG1Affine g1_msm(const std::vector<UnitG1Affine>& points,
                    const std::vector<UnitFr>& scalars);

// Parallel batch update: `pts[i] = pts[i] + [scalars[i]] base` for all i.
// Validates `base` and canonicality of `scalars[i]`; uses a precomputed 4-bit
// affine table for `base` and Montgomery batch Z-inversion across each chunk.
void g1_add_scaled_base_batch(std::vector<UnitG1Affine>& pts,
                              const UnitG1Affine& base,
                              const std::vector<UnitFr>& scalars);

// Safe generator derivation (VLUNIT v1.0 Section 3: sha256-tai-cofactor-v1).
UnitG1Affine derive_safe_generator(std::uint16_t suite_id,
                                   const std::string& family_tag,
                                   std::uint64_t index,
                                   std::uint32_t* hit_counter = nullptr);

std::vector<UnitG1Affine> derive_safe_generators_range(
    std::uint16_t suite_id,
    const std::string& family_tag,
    std::uint64_t start_index,
    std::size_t count);

std::vector<UnitG1Affine> derive_safe_generators(std::uint16_t suite_id,
                                                 const std::string& family_tag,
                                                 std::size_t count);

}  // namespace verilora_unit

#endif
