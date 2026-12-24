#include "opening-file.cuh"
#include "proof-file-validation.cuh"

#include <array>
#include <fstream>
#include <limits>
#include <stdexcept>

namespace {

const std::array<unsigned char, 8> public_magic =
    {{'V', 'L', 'O', 'P', 'U', 'B', 1, 0}};
const std::array<unsigned char, 8> proof_magic =
    {{'V', 'L', 'O', 'P', 'R', 'F', 1, 0}};

void write_bytes(std::ostream& out, const unsigned char* data,
                 std::size_t size) {
    out.write(reinterpret_cast<const char*>(data), size);
    if (!out) throw std::runtime_error("opening file write failed");
}

void read_bytes(std::istream& in, unsigned char* data, std::size_t size) {
    in.read(reinterpret_cast<char*>(data), size);
    if (!in) throw std::runtime_error("opening file truncated");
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

void write_fp(std::ostream& out, const Fp_t& value) {
    for (unsigned i = 0; i < 12; ++i) write_u32(out, value.val[i]);
}

Fp_t read_fp(std::istream& in) {
    Fp_t value{};
    for (unsigned i = 0; i < 12; ++i) value.val[i] = read_u32(in);
    proof_file_validation::require_canonical(value);
    return value;
}

void write_g1(std::ostream& out, const G1Jacobian_t& value) {
    write_fp(out, value.x);
    write_fp(out, value.y);
    write_fp(out, value.z);
}

G1Jacobian_t read_g1(std::istream& in) {
    G1Jacobian_t value{};
    value.x = read_fp(in);
    value.y = read_fp(in);
    value.z = read_fp(in);
    proof_file_validation::require_valid_g1(value);
    return value;
}

void write_magic(std::ostream& out, const std::array<unsigned char, 8>& magic) {
    write_bytes(out, magic.data(), magic.size());
}

void expect_magic(std::istream& in,
                  const std::array<unsigned char, 8>& magic) {
    std::array<unsigned char, 8> found{};
    read_bytes(in, found.data(), found.size());
    if (found != magic) throw std::runtime_error("opening file version mismatch");
}

void expect_end(std::istream& in) {
    if (in.peek() != std::char_traits<char>::eof())
        throw std::runtime_error("opening file has trailing bytes");
}

std::ofstream output(const std::string& path) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) throw std::runtime_error("opening file could not be created");
    return out;
}

std::ifstream input(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("opening file could not be opened");
    return in;
}

void check_public_shape(const OpeningPublicFile& value) {
    if (!value.rows || !value.cols || value.rows > 4096 ||
        value.cols > (1U << 20) ||
        value.commitments.size() != value.rows)
        throw std::runtime_error("invalid opening public shape");
}

}  // namespace

void write_opening_public_file(const std::string& path,
                               const OpeningPublicFile& value) {
    check_public_shape(value);
    std::ofstream out = output(path);
    write_magic(out, public_magic);
    write_u32(out, value.rows);
    write_u32(out, value.cols);
    for (const G1Jacobian_t& point : value.commitments) write_g1(out, point);
}

void write_opening_proof_file(const std::string& path,
                              const OpeningProofFile& value) {
    if (value.elements.empty() || value.elements.size() > 1024)
        throw std::runtime_error("invalid opening proof length");
    std::ofstream out = output(path);
    write_magic(out, proof_magic);
    write_fr(out, value.claim);
    write_u32(out, static_cast<std::uint32_t>(value.elements.size()));
    for (const G1Jacobian_t& point : value.elements) write_g1(out, point);
}

OpeningPublicFile read_opening_public_file(const std::string& path) {
    std::ifstream in = input(path);
    expect_magic(in, public_magic);
    OpeningPublicFile value;
    value.rows = read_u32(in);
    value.cols = read_u32(in);
    if (!value.rows || !value.cols || value.rows > 4096 ||
        value.cols > (1U << 20))
        throw std::runtime_error("invalid opening public shape");
    value.commitments.reserve(value.rows);
    for (std::uint32_t i = 0; i < value.rows; ++i)
        value.commitments.push_back(read_g1(in));
    expect_end(in);
    return value;
}

OpeningProofFile read_opening_proof_file(const std::string& path) {
    std::ifstream in = input(path);
    expect_magic(in, proof_magic);
    OpeningProofFile value;
    value.claim = read_fr(in);
    const std::uint32_t count = read_u32(in);
    if (!count || count > 1024)
        throw std::runtime_error("invalid opening proof length");
    value.elements.reserve(count);
    for (std::uint32_t i = 0; i < count; ++i)
        value.elements.push_back(read_g1(in));
    expect_end(in);
    return value;
}
