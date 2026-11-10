#include "lookup-file.cuh"
#include "proof-file-validation.cuh"

#include <array>
#include <fstream>
#include <stdexcept>

namespace {

const std::array<unsigned char, 8> magic =
    {{'V', 'L', 'L', 'O', 'O', 'K', 1, 0}};

void check_shape(const LookupProofFile& value) {
    if (value.query_size < 2 || value.query_size > (1U << 20) ||
        value.table_size < 2 || value.table_size > (1U << 16) ||
        (value.query_size & (value.query_size - 1)) ||
        (value.table_size & (value.table_size - 1)) ||
        value.query_size < value.table_size ||
        value.rounds.size() != ceilLog2(value.query_size) ||
        value.table_low < -(1 << 20) || value.table_low > (1 << 20))
        throw std::runtime_error("invalid lookup proof shape");
}

void write_bytes(std::ostream& out, const unsigned char* bytes,
                 std::size_t size) {
    out.write(reinterpret_cast<const char*>(bytes), size);
    if (!out) throw std::runtime_error("lookup file write failed");
}

void read_bytes(std::istream& in, unsigned char* bytes, std::size_t size) {
    in.read(reinterpret_cast<char*>(bytes), size);
    if (!in) throw std::runtime_error("lookup file truncated");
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

void write_lookup_proof_file(const std::string& path,
                             const LookupProofFile& value) {
    check_shape(value);
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) throw std::runtime_error("lookup file could not be created");
    write_bytes(out, magic.data(), magic.size());
    write_u32(out, value.query_size);
    write_u32(out, value.table_size);
    write_u32(out, static_cast<std::uint32_t>(value.table_low));
    write_u32(out, static_cast<std::uint32_t>(value.rounds.size()));
    for (const auto& round : value.rounds)
        for (const Fr_t& coefficient : round) write_fr(out, coefficient);
    write_fr(out, value.multiplicity_claim);
    write_fr(out, value.final_claim);
    for (const Fr_t& scalar : value.terminal) write_fr(out, scalar);
}

LookupProofFile read_lookup_proof_file(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("lookup file could not be opened");
    std::array<unsigned char, 8> found{};
    read_bytes(in, found.data(), found.size());
    if (found != magic)
        throw std::runtime_error("lookup file version mismatch");
    LookupProofFile value;
    value.query_size = read_u32(in);
    value.table_size = read_u32(in);
    value.table_low = static_cast<std::int32_t>(read_u32(in));
    const std::uint32_t count = read_u32(in);
    if (count > 20)
        throw std::runtime_error("lookup round count too large");
    value.rounds.resize(count);
    check_shape(value);
    for (auto& round : value.rounds)
        for (Fr_t& coefficient : round) coefficient = read_fr(in);
    value.multiplicity_claim = read_fr(in);
    value.final_claim = read_fr(in);
    for (Fr_t& scalar : value.terminal) scalar = read_fr(in);
    if (in.peek() != std::char_traits<char>::eof())
        throw std::runtime_error("lookup file has trailing bytes");
    return value;
}
