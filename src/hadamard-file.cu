#include "hadamard-file.cuh"
#include "proof-file-validation.cuh"

#include <array>
#include <fstream>
#include <stdexcept>

namespace {

const std::array<unsigned char, 8> magic =
    {{'V', 'L', 'H', 'A', 'D', 'M', 1, 0}};

void check_shape(const HadamardProofFile& value) {
    if (value.size < 2 || value.size > (1U << 20) ||
        (value.size & (value.size - 1)) != 0 ||
        value.rounds.size() != ceilLog2(value.size))
        throw std::runtime_error("invalid hadamard proof shape");
}

void write_bytes(std::ostream& out, const unsigned char* bytes,
                 std::size_t size) {
    out.write(reinterpret_cast<const char*>(bytes), size);
    if (!out) throw std::runtime_error("hadamard file write failed");
}

void read_bytes(std::istream& in, unsigned char* bytes, std::size_t size) {
    in.read(reinterpret_cast<char*>(bytes), size);
    if (!in) throw std::runtime_error("hadamard file truncated");
}

void write_u32(std::ostream& out, std::uint32_t value) {
    unsigned char bytes[4];
    for (unsigned i = 0; i < 4; ++i)
        bytes[i] = static_cast<unsigned char>(value >> (8 * i));
    write_bytes(out, bytes, sizeof(bytes));
}

std::uint32_t read_u32(std::istream& in) {
    unsigned char bytes[4];
    read_bytes(in, bytes, sizeof(bytes));
    std::uint32_t value = 0;
    for (unsigned i = 0; i < 4; ++i)
        value |= static_cast<std::uint32_t>(bytes[i]) << (8 * i);
    return value;
}

void write_fr(std::ostream& out, const Fr_t& value) {
    for (unsigned i = 0; i < 8; ++i) write_u32(out, value.val[i]);
}

Fr_t read_fr(std::istream& in) {
    Fr_t value{};
    for (unsigned i = 0; i < 8; ++i) value.val[i] = read_u32(in);
    proof_file_validation::require_canonical(value);
    return value;
}

}  // namespace

void write_hadamard_proof_file(const std::string& path,
                               const HadamardProofFile& value) {
    check_shape(value);
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) throw std::runtime_error("hadamard file could not be created");
    write_bytes(out, magic.data(), magic.size());
    write_u32(out, value.size);
    write_u32(out, static_cast<std::uint32_t>(value.rounds.size()));
    for (const auto& round : value.rounds)
        for (const Fr_t& coefficient : round) write_fr(out, coefficient);
    write_fr(out, value.final_claim);
}

HadamardProofFile read_hadamard_proof_file(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("hadamard file could not be opened");
    std::array<unsigned char, 8> found{};
    read_bytes(in, found.data(), found.size());
    if (found != magic)
        throw std::runtime_error("hadamard file version mismatch");
    HadamardProofFile value;
    value.size = read_u32(in);
    const std::uint32_t count = read_u32(in);
    if (value.size < 2 || value.size > (1U << 20) ||
        (value.size & (value.size - 1)) != 0 ||
        count != ceilLog2(value.size))
        throw std::runtime_error("invalid hadamard proof shape");
    value.rounds.reserve(count);
    for (std::uint32_t i = 0; i < count; ++i) {
        std::array<Fr_t, 3> round{};
        for (Fr_t& coefficient : round) coefficient = read_fr(in);
        value.rounds.push_back(round);
    }
    value.final_claim = read_fr(in);
    if (in.peek() != std::char_traits<char>::eof())
        throw std::runtime_error("hadamard file has trailing bytes");
    return value;
}
