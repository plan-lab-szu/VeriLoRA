#ifndef VERILORA_LEGACY_OPENING_CPU_HPP
#define VERILORA_LEGACY_OPENING_CPU_HPP

// Pure-CPU legacy v1 opening file reader, legacy Fiat-Shamir transcript, and
// pure-CPU multilinear opening verifier (zero CUDA headers, zero GPU kernels).

#include "unit-bls12-381.hpp"

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace verilora_legacy_cpu {

struct LegacyFr {
    std::array<std::uint32_t, 8> val{};

    bool operator==(const LegacyFr& other) const noexcept {
        return val == other.val;
    }
    bool operator!=(const LegacyFr& other) const noexcept {
        return val != other.val;
    }
};

struct LegacyFp {
    std::array<std::uint32_t, 12> val{};
};

struct LegacyG1Jacobian {
    LegacyFp x{};
    LegacyFp y{};
    LegacyFp z{};
};

struct LegacyOpeningPublicFile {
    std::uint32_t rows = 0;
    std::uint32_t cols = 0;
    std::vector<LegacyG1Jacobian> commitments;
};

struct LegacyOpeningProofFile {
    LegacyFr claim{};
    std::vector<LegacyG1Jacobian> elements;
};

struct LegacyHadamardProofFile {
    std::uint32_t size = 0;
    std::vector<std::array<LegacyFr, 3>> rounds;
    LegacyFr final_claim{};
};

struct LegacyLookupProofFile {
    std::uint32_t query_size = 0;
    std::uint32_t table_size = 0;
    std::int32_t table_low = 0;
    std::vector<std::array<LegacyFr, 4>> rounds;
    LegacyFr multiplicity_claim{};
    LegacyFr final_claim{};
    std::array<LegacyFr, 5> terminal{};  // A, S, B, T, m.
};

std::uint32_t ceil_log2(std::uint32_t num) noexcept;

std::string format_fr(const LegacyFr& value);
std::string format_fp(const LegacyFp& value);
std::string format_g1(const LegacyG1Jacobian& value);

verilora_unit::UnitFr legacy_fr_to_unit_checked(const LegacyFr& value);
verilora_unit::UnitG1Affine legacy_g1_to_unit_checked(
    const LegacyG1Jacobian& value);

// Pure-CPU implementation of the legacy SHA-256 Fiat-Shamir transcript
// ("VeriLoRA-ZK-Training-FiatShamir-v1"), matching src/proof-transcript.cu.
class LegacyTranscriptCpu {
 public:
    LegacyTranscriptCpu();

    void absorb(const std::string& tag, const std::string& value);
    void absorb_uint(const std::string& tag, std::uint32_t value);
    void absorb_fr(const std::string& tag, const LegacyFr& value);
    void absorb_g1(const std::string& tag, const LegacyG1Jacobian& value);
    void absorb_poly(const std::string& tag,
                     const std::vector<LegacyFr>& coefficients);

    std::vector<LegacyFr> challenge_vec(const std::string& tag,
                                        std::uint32_t len) const;
    std::vector<LegacyFr> random_vec(std::uint32_t len);

    const std::string& state_hex() const noexcept { return state_hex_; }
    std::string digest_hex() const { return "0x" + state_hex_; }

 private:
    std::string state_hex_;
    std::uint64_t challenge_counter_ = 0;
};

LegacyOpeningPublicFile read_legacy_opening_public_file(
    const std::string& path);
LegacyOpeningProofFile read_legacy_opening_proof_file(
    const std::string& path);
LegacyHadamardProofFile read_legacy_hadamard_proof_file(
    const std::string& path);
LegacyLookupProofFile read_legacy_lookup_proof_file(
    const std::string& path);

verilora_unit::UnitFr eval_poly_cpu(
    const std::vector<verilora_unit::UnitFr>& coeffs,
    const verilora_unit::UnitFr& x);
verilora_unit::UnitFr eq_scalar_cpu(
    const verilora_unit::UnitFr& u,
    const verilora_unit::UnitFr& v);

// Pure-CPU verifier for legacy multilinear openings (zero GPU kernels).
// Validates all scalars and group elements before checking the folding equations
// against verifier-derived safe generators.
bool verify_legacy_multilinear_opening_cpu(
    const std::vector<verilora_unit::UnitG1Affine>& generators,
    const std::vector<verilora_unit::UnitG1Affine>& commitments,
    const std::vector<verilora_unit::UnitFr>& point,
    const verilora_unit::UnitFr& opening,
    const std::vector<verilora_unit::UnitG1Affine>& proof);

}  // namespace verilora_legacy_cpu

#endif
