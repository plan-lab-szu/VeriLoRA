#ifndef PROOF_FILE_VALIDATION_CUH
#define PROOF_FILE_VALIDATION_CUH

#include "fr-tensor.cuh"
#include "g1-tensor.cuh"
#include "unit-bls12-381.hpp"

#include <cstdint>
#include <stdexcept>

namespace proof_file_validation {

template <std::size_t N>
bool below_modulus(const unsigned int (&limbs)[N],
                   const std::uint32_t (&modulus)[N]) {
    for (std::size_t i = N; i != 0; --i) {
        if (limbs[i - 1] < modulus[i - 1]) return true;
        if (limbs[i - 1] > modulus[i - 1]) return false;
    }
    return false;
}

// Host-side copies of the moduli in bls12-381.cu for file decoding only.
static const std::uint32_t scalar_modulus[8] = {
    1U, 4294967295U, 4294859774U, 1404937218U,
    161601541U, 859428872U, 698187080U, 1944954707U
};
static const std::uint32_t base_modulus[12] = {
    4294945451U, 3120496639U, 2975072255U, 514588670U,
    4138792484U, 1731252896U, 4085584575U, 1685539716U,
    1129032919U, 1260103606U, 964683418U, 436277738U
};

inline void require_canonical(const Fr_t& value) {
    if (!below_modulus(value.val, scalar_modulus))
        throw std::runtime_error("non-canonical scalar field element");
}

inline void require_canonical(const Fp_t& value) {
    if (!below_modulus(value.val, base_modulus))
        throw std::runtime_error("non-canonical base field element");
}

// Validate a Montgomery-Jacobian G1 point (x, y, z) on the file/verifier boundary:
//   - all Fp coordinates canonical (< p),
//   - if z == 0, only the unique canonical infinity encoding (0, Fp_ONE_mont, 0)
//     matching blstrs__g1__G1Affine_ZERO is accepted (arbitrary (X, Y, 0) rejected),
//   - if z != 0, affine point satisfies y^2 = x^3 + 4 and prime-order subgroup check.
inline void require_valid_g1(const G1Jacobian_t& value) {
    require_canonical(value.x);
    require_canonical(value.y);
    require_canonical(value.z);
    (void)verilora_unit::g1_from_mont_jacobian_checked(
        value.x.val, value.y.val, value.z.val);
}

}  // namespace proof_file_validation

#endif
