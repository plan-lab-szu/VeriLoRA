#ifndef OPENING_FILE_CUH
#define OPENING_FILE_CUH

#include "multilinear-opening.cuh"

#include <cstdint>
#include <string>
#include <vector>

// Version 1 opening records contain public row commitments separately from
// the claimed value and proof elements. All limbs are little-endian uint32s.
struct OpeningPublicFile {
    std::uint32_t rows = 0;
    std::uint32_t cols = 0;
    std::vector<G1Jacobian_t> commitments;
};

struct OpeningProofFile {
    Fr_t claim{};
    std::vector<G1Jacobian_t> elements;
};

void write_opening_public_file(const std::string& path,
                               const OpeningPublicFile& value);
void write_opening_proof_file(const std::string& path,
                              const OpeningProofFile& value);
OpeningPublicFile read_opening_public_file(const std::string& path);
OpeningProofFile read_opening_proof_file(const std::string& path);

#endif
