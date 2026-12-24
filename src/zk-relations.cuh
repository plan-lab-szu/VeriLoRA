#ifndef ZK_RELATIONS_CUH
#define ZK_RELATIONS_CUH

#include "fr-tensor.cuh"
#include "polynomial.cuh"
#include "tlookup.cuh"

#include <array>
#include <cstdint>
#include <string>
#include <vector>

using RelationUInt128 = unsigned __int128;

struct RelationProofStats {
    std::uint64_t hadamard_rounds = 0;
    std::uint64_t lookup_polynomials = 0;
    std::uint64_t linear_claims = 0;
};

Fr_t relation_u128_to_fr(RelationUInt128 value);
RelationUInt128 relation_fr_to_u128(const Fr_t& value);

void zkrel_prove_linear_equal(const FrTensor& left,
                                const FrTensor& right,
                                RelationProofStats& stats,
                                const std::string& tag);

void zkrel_prove_hadamard(const FrTensor& out,
                            const FrTensor& left,
                            const FrTensor& right,
                            RelationProofStats& stats,
                            const std::string& tag);

void zkrel_prove_binary(const FrTensor& bits,
                          RelationProofStats& stats,
                          const std::string& tag);

void zkrel_prove_lookup_range(const FrTensor& values,
                                tLookupRange& range,
                                RelationProofStats& stats,
                                const std::string& tag);

// Prove each value is reconstructed from `used_limbs` little-endian 16-bit
// limbs and prove every limb belongs to the public [0, 2^16) table.
void zkrel_prove_radix16(
    const FrTensor& values,
    const std::vector<std::array<std::uint16_t, 8>>& limbs,
    uint used_limbs,
    tLookupRange& u16_range,
    RelationProofStats& stats,
    const std::string& tag);

#endif
