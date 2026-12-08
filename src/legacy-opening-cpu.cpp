#include "legacy-opening-cpu.hpp"

#include "sha256.hpp"
#include "unit-ipa.hpp"

#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>

namespace verilora_legacy_cpu {
namespace {

const std::array<unsigned char, 8> kPublicMagic = {
    {'V', 'L', 'O', 'P', 'U', 'B', 1, 0}};
const std::array<unsigned char, 8> kProofMagic = {
    {'V', 'L', 'O', 'P', 'R', 'F', 1, 0}};
const std::array<unsigned char, 8> kHadamardMagic = {
    {'V', 'L', 'H', 'A', 'D', 'M', 1, 0}};
const std::array<unsigned char, 8> kLookupMagic = {
    {'V', 'L', 'L', 'O', 'O', 'K', 1, 0}};

std::string sha256_hex(const std::string& input) {
    return verilora_sha256::hex(verilora_sha256::hash(input));
}

void read_bytes(std::istream& in, unsigned char* data, std::size_t size) {
    in.read(reinterpret_cast<char*>(data), static_cast<std::streamsize>(size));
    if (!in) throw std::runtime_error("opening file truncated");
}

std::uint32_t read_u32(std::istream& in) {
    unsigned char bytes[4];
    read_bytes(in, bytes, sizeof(bytes));
    std::uint32_t value = 0;
    for (unsigned i = 0; i < 4; ++i) {
        value |= static_cast<std::uint32_t>(bytes[i]) << (8 * i);
    }
    return value;
}

LegacyFr read_fr(std::istream& in) {
    LegacyFr value{};
    for (unsigned i = 0; i < 8; ++i) value.val[i] = read_u32(in);
    (void)legacy_fr_to_unit_checked(value);
    return value;
}

LegacyFp read_fp(std::istream& in) {
    LegacyFp value{};
    for (unsigned i = 0; i < 12; ++i) value.val[i] = read_u32(in);
    verilora_unit::UnitFp fp{};
    fp.limbs = value.val;
    if (!verilora_unit::fp_is_canonical(fp)) {
        throw std::runtime_error("non-canonical base field element");
    }
    return value;
}

LegacyG1Jacobian read_g1(std::istream& in) {
    LegacyG1Jacobian value{};
    value.x = read_fp(in);
    value.y = read_fp(in);
    value.z = read_fp(in);
    (void)legacy_g1_to_unit_checked(value);
    return value;
}

void expect_magic(std::istream& in,
                  const std::array<unsigned char, 8>& magic) {
    std::array<unsigned char, 8> found{};
    read_bytes(in, found.data(), found.size());
    if (found != magic) {
        throw std::runtime_error("opening file version mismatch");
    }
}

void expect_end(std::istream& in) {
    if (in.peek() != std::char_traits<char>::eof()) {
        throw std::runtime_error("opening file has trailing bytes");
    }
}

std::ifstream open_input(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("opening file could not be opened");
    return in;
}

LegacyFr scalar_from_sha256_wide(const std::string& input) {
    const verilora_sha256::Digest d0 = verilora_sha256::hash(input + "|wide|0");
    const verilora_sha256::Digest d1 = verilora_sha256::hash(input + "|wide|1");
    std::uint8_t wide[64];
    std::memcpy(wide, d0.data(), 32);
    std::memcpy(wide + 32, d1.data(), 32);
    const verilora_unit::UnitFr reduced = verilora_unit::fr_from_wide_be64(wide);
    LegacyFr out{};
    out.val = reduced.limbs;
    return out;
}

}  // namespace

std::uint32_t ceil_log2(std::uint32_t num) noexcept {
    if (num == 0) return 0;
    num--;
    std::uint32_t result = 0;
    while (num > 0) {
        num >>= 1;
        ++result;
    }
    return result;
}

std::string format_fr(const LegacyFr& value) {
    std::ostringstream os;
    os << "0x" << std::hex;
    for (unsigned i = 8; i > 0; --i) {
        os << std::setfill('0') << std::setw(8) << value.val[i - 1];
    }
    return os.str();
}

std::string format_fp(const LegacyFp& value) {
    std::ostringstream os;
    os << "0x" << std::hex;
    for (unsigned i = 12; i > 0; --i) {
        os << std::setfill('0') << std::setw(8) << value.val[i - 1];
    }
    return os.str();
}

std::string format_g1(const LegacyG1Jacobian& value) {
    return "(" + format_fp(value.x) + ", " + format_fp(value.y) + ", " +
           format_fp(value.z) + ")";
}

verilora_unit::UnitFr legacy_fr_to_unit_checked(const LegacyFr& value) {
    verilora_unit::UnitFr out{};
    out.limbs = value.val;
    if (!verilora_unit::fr_is_canonical(out)) {
        throw std::runtime_error("non-canonical scalar field element");
    }
    return out;
}

verilora_unit::UnitG1Affine legacy_g1_to_unit_checked(
    const LegacyG1Jacobian& value) {
    verilora_unit::UnitFp x{}, y{}, z{};
    x.limbs = value.x.val;
    y.limbs = value.y.val;
    z.limbs = value.z.val;
    if (!verilora_unit::fp_is_canonical(x) ||
        !verilora_unit::fp_is_canonical(y) ||
        !verilora_unit::fp_is_canonical(z)) {
        throw std::runtime_error("non-canonical base field element");
    }
    return verilora_unit::g1_from_mont_jacobian_checked(
        value.x.val.data(), value.y.val.data(), value.z.val.data());
}

LegacyTranscriptCpu::LegacyTranscriptCpu()
    : state_hex_(sha256_hex("VeriLoRA-ZK-Training-FiatShamir-v1")) {
    absorb("domain", "VeriLoRA-ZK-Training-FiatShamir-v1");
    const char* root = std::getenv("VERILORA_FS_ROOT");
    if (root && *root) absorb("verilora.fs_root", std::string(root));
}

void LegacyTranscriptCpu::absorb(const std::string& tag,
                                 const std::string& value) {
    state_hex_ = sha256_hex(state_hex_ + "|absorb|" + tag + "|" + value);
}

void LegacyTranscriptCpu::absorb_uint(const std::string& tag,
                                      std::uint32_t value) {
    absorb(tag, std::to_string(value));
}

void LegacyTranscriptCpu::absorb_fr(const std::string& tag,
                                    const LegacyFr& value) {
    absorb(tag, format_fr(value));
}

void LegacyTranscriptCpu::absorb_g1(const std::string& tag,
                                    const LegacyG1Jacobian& value) {
    absorb(tag, format_g1(value));
}

void LegacyTranscriptCpu::absorb_poly(const std::string& tag,
                                      const std::vector<LegacyFr>& coefficients) {
    if (coefficients.empty()) {
        throw std::runtime_error("empty polynomial in transcript");
    }
    absorb_uint(tag + ".degree",
                static_cast<std::uint32_t>(coefficients.size() - 1));
    for (std::size_t i = 0; i < coefficients.size(); ++i) {
        absorb_fr(tag + ".coefficient." + std::to_string(i), coefficients[i]);
    }
}

std::vector<LegacyFr> LegacyTranscriptCpu::challenge_vec(
    const std::string& tag, std::uint32_t len) const {
    std::vector<LegacyFr> out;
    out.reserve(len);
    for (std::uint32_t i = 0; i < len; ++i) {
        out.push_back(scalar_from_sha256_wide(
            state_hex_ + "|challenge|" + tag + "|" + std::to_string(i)));
    }
    return out;
}

std::vector<LegacyFr> LegacyTranscriptCpu::random_vec(std::uint32_t len) {
    const std::string request =
        "legacy.random_vec." + std::to_string(challenge_counter_++);
    absorb("challenge.request", request);
    absorb_uint("challenge.length", len);
    std::vector<LegacyFr> out = challenge_vec(request, len);
    for (std::size_t i = 0; i < out.size(); ++i) {
        absorb_fr("challenge.response." + std::to_string(i), out[i]);
    }
    return out;
}

LegacyOpeningPublicFile read_legacy_opening_public_file(
    const std::string& path) {
    std::ifstream in = open_input(path);
    expect_magic(in, kPublicMagic);
    LegacyOpeningPublicFile value{};
    value.rows = read_u32(in);
    value.cols = read_u32(in);
    if (!value.rows || !value.cols || value.rows > 4096 ||
        value.cols > (1U << 20)) {
        throw std::runtime_error("invalid opening public shape");
    }
    value.commitments.reserve(value.rows);
    for (std::uint32_t i = 0; i < value.rows; ++i) {
        value.commitments.push_back(read_g1(in));
    }
    expect_end(in);
    return value;
}

LegacyOpeningProofFile read_legacy_opening_proof_file(
    const std::string& path) {
    std::ifstream in = open_input(path);
    expect_magic(in, kProofMagic);
    LegacyOpeningProofFile value{};
    value.claim = read_fr(in);
    const std::uint32_t count = read_u32(in);
    if (!count || count > 1024) {
        throw std::runtime_error("invalid opening proof length");
    }
    value.elements.reserve(count);
    for (std::uint32_t i = 0; i < count; ++i) {
        value.elements.push_back(read_g1(in));
    }
    expect_end(in);
    return value;
}

LegacyHadamardProofFile read_legacy_hadamard_proof_file(
    const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("hadamard file could not be opened");
    std::array<unsigned char, 8> found{};
    read_bytes(in, found.data(), found.size());
    if (found != kHadamardMagic) {
        throw std::runtime_error("hadamard file version mismatch");
    }
    LegacyHadamardProofFile value{};
    value.size = read_u32(in);
    const std::uint32_t count = read_u32(in);
    if (value.size < 2 || value.size > (1U << 20) ||
        (value.size & (value.size - 1)) != 0 ||
        count != ceil_log2(value.size)) {
        throw std::runtime_error("invalid hadamard proof shape");
    }
    value.rounds.reserve(count);
    for (std::uint32_t i = 0; i < count; ++i) {
        std::array<LegacyFr, 3> round{};
        for (LegacyFr& coeff : round) coeff = read_fr(in);
        value.rounds.push_back(round);
    }
    value.final_claim = read_fr(in);
    if (in.peek() != std::char_traits<char>::eof()) {
        throw std::runtime_error("hadamard file has trailing bytes");
    }
    return value;
}

LegacyLookupProofFile read_legacy_lookup_proof_file(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("lookup file could not be opened");
    std::array<unsigned char, 8> found{};
    read_bytes(in, found.data(), found.size());
    if (found != kLookupMagic) {
        throw std::runtime_error("lookup file version mismatch");
    }
    LegacyLookupProofFile value{};
    value.query_size = read_u32(in);
    value.table_size = read_u32(in);
    value.table_low = static_cast<std::int32_t>(read_u32(in));
    const std::uint32_t count = read_u32(in);
    if (count > 20) {
        throw std::runtime_error("lookup round count too large");
    }
    if (value.query_size < 2 || value.query_size > (1U << 20) ||
        value.table_size < 2 || value.table_size > (1U << 16) ||
        (value.query_size & (value.query_size - 1)) != 0 ||
        (value.table_size & (value.table_size - 1)) != 0 ||
        value.query_size < value.table_size ||
        count != ceil_log2(value.query_size) ||
        value.table_low < -(1 << 20) || value.table_low > (1 << 20)) {
        throw std::runtime_error("invalid lookup proof shape");
    }
    value.rounds.resize(count);
    for (auto& round : value.rounds) {
        for (LegacyFr& coeff : round) coeff = read_fr(in);
    }
    value.multiplicity_claim = read_fr(in);
    value.final_claim = read_fr(in);
    for (LegacyFr& scalar : value.terminal) scalar = read_fr(in);
    if (in.peek() != std::char_traits<char>::eof()) {
        throw std::runtime_error("lookup file has trailing bytes");
    }
    return value;
}

verilora_unit::UnitFr eval_poly_cpu(
    const std::vector<verilora_unit::UnitFr>& coeffs,
    const verilora_unit::UnitFr& x) {
    using namespace verilora_unit;
    UnitFr acc = fr_zero();
    for (std::size_t i = coeffs.size(); i > 0; --i) {
        acc = fr_add(fr_mul(acc, x), coeffs[i - 1]);
    }
    return acc;
}

verilora_unit::UnitFr eq_scalar_cpu(const verilora_unit::UnitFr& u,
                                    const verilora_unit::UnitFr& v) {
    using namespace verilora_unit;
    const UnitFr one = fr_one();
    return fr_add(fr_mul(fr_sub(one, u), fr_sub(one, v)), fr_mul(u, v));
}

bool verify_legacy_multilinear_opening_cpu(
    const std::vector<verilora_unit::UnitG1Affine>& generators,
    const std::vector<verilora_unit::UnitG1Affine>& commitments,
    const std::vector<verilora_unit::UnitFr>& point,
    const verilora_unit::UnitFr& opening,
    const std::vector<verilora_unit::UnitG1Affine>& proof) {
    using namespace verilora_unit;
    if (commitments.empty() || generators.empty()) return false;
    const std::uint32_t row_log =
        ceil_log2(static_cast<std::uint32_t>(commitments.size()));
    if (point.size() < row_log) return false;

    const std::vector<UnitFr> u_out(point.end() - row_log, point.end());
    const std::vector<UnitFr> u_in(point.begin(), point.end() - row_log);
    const std::size_t rounds = u_in.size();
    if (rounds > 20 || row_log > 16) return false;
    if (generators.size() > (static_cast<std::size_t>(1) << rounds)) {
        return false;
    }
    if (proof.size() != 4 * rounds + 1) return false;

    try {
        if (!fr_is_canonical(opening)) return false;
        for (const UnitFr& coord : point) {
            if (!fr_is_canonical(coord)) return false;
        }
        for (const UnitG1Affine& row_c : commitments) {
            g1_validate_or_throw(row_c);
        }
        for (const UnitG1Affine& elem : proof) {
            g1_validate_or_throw(elem);
        }
    } catch (const std::exception&) {
        return false;
    }

    UnitG1Affine current = commitments[0];
    if (commitments.size() > 1) {
        std::vector<UnitFr> w_out = unit_mle_weights(u_out);
        w_out.resize(commitments.size());
        current = g1_msm(commitments, w_out);
    }

    const UnitFr one = fr_one();
    for (std::size_t round = 0; round < rounds; ++round) {
        const UnitG1Affine& c00 = proof[4 * round];
        const UnitG1Affine& c01 = proof[4 * round + 1];
        const UnitG1Affine& c10 = proof[4 * round + 2];
        const UnitG1Affine& c11 = proof[4 * round + 3];
        if (current != g1_add(c00, c11)) return false;
        const UnitFr& u = u_in[round];
        const UnitFr one_minus_u = fr_sub(one, u);
        const UnitFr cross = fr_mul(u, one_minus_u);
        UnitG1Affine next = g1_mul(c00, fr_sqr(one_minus_u));
        next = g1_add(next, g1_mul(g1_add(c01, c10), cross));
        next = g1_add(next, g1_mul(c11, fr_sqr(u)));
        current = next;
    }

    std::vector<UnitFr> w_in = unit_mle_weights(u_in);
    w_in.resize(generators.size());
    const UnitG1Affine final_generator = g1_msm(generators, w_in);
    if (final_generator != proof.back()) return false;
    return current == g1_mul(final_generator, opening);
}

}  // namespace verilora_legacy_cpu
