#ifndef HADAMARD_FILE_CUH
#define HADAMARD_FILE_CUH

#include "opening-file.cuh"

#include <array>
#include <cstdint>
#include <string>
#include <vector>

struct HadamardProofFile {
    std::uint32_t size = 0;
    std::vector<std::array<Fr_t, 3>> rounds;
    Fr_t final_claim{};
};

void write_hadamard_proof_file(const std::string& path,
                               const HadamardProofFile& value);
HadamardProofFile read_hadamard_proof_file(const std::string& path);

#endif
