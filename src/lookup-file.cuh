#ifndef LOOKUP_FILE_CUH
#define LOOKUP_FILE_CUH

#include "opening-file.cuh"

#include <array>
#include <cstdint>
#include <string>
#include <vector>

struct LookupProofFile {
    std::uint32_t query_size = 0;
    std::uint32_t table_size = 0;
    std::int32_t table_low = 0;
    std::vector<std::array<Fr_t, 4>> rounds;
    Fr_t multiplicity_claim{};
    Fr_t final_claim{};
    std::array<Fr_t, 5> terminal{};  // A, S, B, T, m.
};

void write_lookup_proof_file(const std::string& path,
                             const LookupProofFile& value);
LookupProofFile read_lookup_proof_file(const std::string& path);

#endif
