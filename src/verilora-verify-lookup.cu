#include "legacy-opening-cpu.hpp"
#include "unit-bls12-381.hpp"
#include "unit-ipa.hpp"

#include <chrono>
#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace verilora_legacy_cpu;
using namespace verilora_unit;

void require_shape(const LegacyOpeningPublicFile& value, std::uint32_t size) {
    if (value.rows != 1 || value.cols != size ||
        value.commitments.size() != 1) {
        throw std::runtime_error("lookup commitment shape mismatch");
    }
}

std::vector<UnitG1Affine> absorb_opening(LegacyTranscriptCpu& transcript,
                                         const std::string& label,
                                         const LegacyOpeningProofFile& proof) {
    transcript.absorb_fr(label + ".claim", proof.claim);
    transcript.absorb_uint(label + ".size",
                           static_cast<std::uint32_t>(proof.elements.size()));
    std::vector<UnitG1Affine> out;
    out.reserve(proof.elements.size());
    for (const LegacyG1Jacobian& element : proof.elements) {
        transcript.absorb_g1(label + ".element", element);
        out.push_back(legacy_g1_to_unit_checked(element));
    }
    return out;
}

std::int32_t parse_low(const std::string& text) {
    std::size_t end = 0;
    const long long value = std::stoll(text, &end, 10);
    if (end != text.size() ||
        value < std::numeric_limits<std::int32_t>::min() ||
        value > std::numeric_limits<std::int32_t>::max()) {
        throw std::runtime_error("invalid expected range lower bound");
    }
    return static_cast<std::int32_t>(value);
}

std::uint32_t parse_size(const std::string& text) {
    std::size_t end = 0;
    const unsigned long long value = std::stoull(text, &end, 10);
    if (end != text.size() || value > (1U << 16) || value < 2) {
        throw std::runtime_error("invalid expected range size");
    }
    return static_cast<std::uint32_t>(value);
}

bool verify_lookup_terminal_cpu(
    const UnitFr& claim, const UnitFr& a, const UnitFr& s,
    const UnitFr& b, const UnitFr& t, const UnitFr& m,
    const UnitFr& alpha, const UnitFr& beta,
    const UnitFr& inverse_size_ratio, const UnitFr& alpha_square) {
    const UnitFr term1 = fr_mul(alpha, fr_mul(a, fr_add(s, beta)));
    const UnitFr term2 = fr_mul(
        fr_mul(inverse_size_ratio, alpha_square),
        fr_mul(b, fr_add(t, beta)));
    const UnitFr term4 = fr_mul(inverse_size_ratio, fr_mul(m, b));
    const UnitFr rhs = fr_sub(fr_add(fr_add(term1, term2), a), term4);
    return claim == rhs;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 4) {
        std::cerr << "usage: verilora-verify-lookup DIRECTORY EXPECTED_LOW EXPECTED_SIZE\n";
        return 2;
    }
    const auto start = std::chrono::steady_clock::now();
    try {
        const std::string dir = argv[1];
        const std::int32_t expected_low = parse_low(argv[2]);
        const std::uint32_t expected_size = parse_size(argv[3]);
        const LegacyLookupProofFile rounds =
            read_legacy_lookup_proof_file(dir + "/rounds.proof");
        if (rounds.table_low != expected_low ||
            rounds.table_size != expected_size) {
            throw std::runtime_error("lookup public range mismatch");
        }
        const LegacyOpeningPublicFile query =
            read_legacy_opening_public_file(dir + "/query.public");
        const LegacyOpeningPublicFile inverse =
            read_legacy_opening_public_file(dir + "/inverse-query.public");
        const LegacyOpeningPublicFile multiplicity =
            read_legacy_opening_public_file(dir + "/multiplicity.public");
        const LegacyOpeningProofFile query_proof =
            read_legacy_opening_proof_file(dir + "/query.proof");
        const LegacyOpeningProofFile inverse_proof =
            read_legacy_opening_proof_file(dir + "/inverse-query.proof");
        const LegacyOpeningProofFile multiplicity_proof =
            read_legacy_opening_proof_file(dir + "/multiplicity.proof");
        require_shape(query, rounds.query_size);
        require_shape(inverse, rounds.query_size);
        require_shape(multiplicity, rounds.table_size);

        LegacyTranscriptCpu transcript;
        transcript.absorb("program", "verilora-lookup-file-v1");
        transcript.absorb("commitment.generator-suite",
                          "sha256-tai-cofactor-v1");
        transcript.absorb_uint("commitment.generator-width", rounds.query_size);
        transcript.absorb("commitment.generator-suite",
                          "sha256-tai-cofactor-v1");
        transcript.absorb_uint("commitment.generator-width", rounds.table_size);
        const std::vector<UnitG1Affine> query_generators = derive_safe_generators(
            kGeneratorSuiteSha256TaiCofactorV1, "hyrax-col", rounds.query_size);
        const std::vector<UnitG1Affine> table_generators(
            query_generators.begin(),
            query_generators.begin() +
                static_cast<std::ptrdiff_t>(rounds.table_size));

        transcript.absorb("relation", "lookup-range");
        transcript.absorb_uint("lookup.query-size", rounds.query_size);
        transcript.absorb_uint("lookup.table-size", rounds.table_size);
        transcript.absorb("lookup.table-low", std::to_string(rounds.table_low));
        transcript.absorb_g1("lookup.query-commitment", query.commitments[0]);
        transcript.absorb_g1("lookup.multiplicity-commitment",
                             multiplicity.commitments[0]);

        const UnitFr beta = legacy_fr_to_unit_checked(transcript.random_vec(1)[0]);
        transcript.absorb_g1("lookup.inverse-query-commitment",
                             inverse.commitments[0]);
        const UnitFr alpha = legacy_fr_to_unit_checked(transcript.random_vec(1)[0]);
        const std::vector<LegacyFr> u_raw =
            transcript.random_vec(ceil_log2(rounds.query_size));
        std::vector<UnitFr> u(u_raw.size());
        for (std::size_t i = 0; i < u_raw.size(); ++i) {
            u[i] = legacy_fr_to_unit_checked(u_raw[i]);
        }

        const std::size_t phase1_count =
            ceil_log2(rounds.query_size / rounds.table_size);
        const std::size_t phase2_count = ceil_log2(rounds.table_size);
        std::vector<UnitFr> v1(phase1_count), v2(phase2_count);
        const UnitFr zero = fr_zero();
        const UnitFr one = fr_one();
        UnitFr claim = fr_add(alpha, fr_sqr(alpha));
        LegacyFr init_claim_raw{};
        init_claim_raw.val = claim.limbs;
        transcript.absorb_fr("lookup.initial-claim", init_claim_raw);
        transcript.absorb_fr("lookup.multiplicity-claim",
                             rounds.multiplicity_claim);

        for (std::size_t i = 0; i < rounds.rounds.size(); ++i) {
            const std::vector<LegacyFr> raw_coeffs(
                rounds.rounds[i].begin(), rounds.rounds[i].end());
            transcript.absorb_poly(
                i < phase1_count ? "lookup.phase1.round"
                                 : "lookup.phase2.round",
                raw_coeffs);
            std::vector<UnitFr> poly(4);
            for (std::size_t c = 0; c < 4; ++c) {
                poly[c] = legacy_fr_to_unit_checked(raw_coeffs[c]);
            }
            if (claim != fr_add(eval_poly_cpu(poly, zero),
                                eval_poly_cpu(poly, one))) {
                throw std::runtime_error("lookup sumcheck round mismatch");
            }
            const UnitFr challenge =
                legacy_fr_to_unit_checked(transcript.random_vec(1)[0]);
            if (i < phase1_count) {
                v1[phase1_count - i - 1] = challenge;
            } else {
                v2[phase2_count - (i - phase1_count) - 1] = challenge;
            }
            claim = eval_poly_cpu(poly, challenge);
        }

        const UnitFr final_claim = legacy_fr_to_unit_checked(rounds.final_claim);
        if (claim != final_claim) {
            throw std::runtime_error("lookup final claim mismatch");
        }
        transcript.absorb_fr("lookup.terminal-A", rounds.terminal[0]);
        transcript.absorb_fr("lookup.terminal-S", rounds.terminal[1]);
        transcript.absorb_fr("lookup.terminal-B", rounds.terminal[2]);
        transcript.absorb_fr("lookup.terminal-T", rounds.terminal[3]);
        transcript.absorb_fr("lookup.terminal-m", rounds.terminal[4]);

        std::array<UnitFr, 5> terminal{};
        for (std::size_t i = 0; i < 5; ++i) {
            terminal[i] = legacy_fr_to_unit_checked(rounds.terminal[i]);
        }

        std::vector<UnitFr> full_point = v2;
        full_point.insert(full_point.end(), v1.begin(), v1.end());
        UnitFr alpha_final = alpha;
        UnitFr alpha_square = fr_sqr(alpha);
        for (std::size_t i = 0; i < full_point.size(); ++i) {
            const UnitFr equality = eq_scalar_cpu(u[i], full_point[i]);
            alpha_final = fr_mul(alpha_final, equality);
            if (i < phase2_count) {
                alpha_square = fr_mul(alpha_square, equality);
            }
        }
        const UnitFr inv_ratio = fr_mul(
            fr_from_u64(rounds.table_size),
            fr_inv(fr_from_u64(rounds.query_size)));
        if (!verify_lookup_terminal_cpu(
                claim, terminal[0], terminal[1], terminal[2], terminal[3],
                terminal[4], alpha_final, beta, inv_ratio, alpha_square)) {
            throw std::runtime_error("lookup terminal mismatch");
        }
        transcript.absorb_fr("lookup.final-claim", rounds.final_claim);

        // Compute public table and inverse table MLE evaluations at v2 on pure CPU.
        const std::vector<UnitFr> w_v2 = unit_mle_weights(v2);
        UnitFr table_eval = fr_zero();
        UnitFr inv_table_eval = fr_zero();
        for (std::uint32_t i = 0; i < rounds.table_size; ++i) {
            const UnitFr t_i = fr_from_i64(
                static_cast<std::int64_t>(rounds.table_low) +
                static_cast<std::int64_t>(i));
            const UnitFr denom = fr_add(t_i, beta);
            if (fr_is_zero(denom)) {
                throw std::runtime_error("lookup zero denominator");
            }
            const UnitFr b_i = fr_inv(denom);
            table_eval = fr_add(table_eval, fr_mul(w_v2[i], t_i));
            inv_table_eval = fr_add(inv_table_eval, fr_mul(w_v2[i], b_i));
        }

        const UnitFr query_claim = legacy_fr_to_unit_checked(query_proof.claim);
        const UnitFr inv_claim = legacy_fr_to_unit_checked(inverse_proof.claim);
        const UnitFr mult_claim =
            legacy_fr_to_unit_checked(multiplicity_proof.claim);
        if (terminal[0] != inv_claim ||
            terminal[1] != query_claim ||
            terminal[2] != inv_table_eval ||
            terminal[3] != table_eval ||
            terminal[4] != mult_claim) {
            throw std::runtime_error("lookup terminal opening mismatch");
        }

        const std::vector<UnitG1Affine> query_elems =
            absorb_opening(transcript, "lookup.query-opening", query_proof);
        const std::vector<UnitG1Affine> inv_elems =
            absorb_opening(transcript, "lookup.inverse-query-opening", inverse_proof);
        const std::vector<UnitG1Affine> mult_elems =
            absorb_opening(transcript, "lookup.multiplicity-opening", multiplicity_proof);

        const std::vector<UnitG1Affine> query_com(
            1, legacy_g1_to_unit_checked(query.commitments[0]));
        const std::vector<UnitG1Affine> inv_com(
            1, legacy_g1_to_unit_checked(inverse.commitments[0]));
        const std::vector<UnitG1Affine> mult_com(
            1, legacy_g1_to_unit_checked(multiplicity.commitments[0]));

        if (!verify_legacy_multilinear_opening_cpu(
                query_generators, query_com, full_point, query_claim, query_elems) ||
            !verify_legacy_multilinear_opening_cpu(
                query_generators, inv_com, full_point, inv_claim, inv_elems) ||
            !verify_legacy_multilinear_opening_cpu(
                table_generators, mult_com, v2, mult_claim, mult_elems)) {
            throw std::runtime_error("lookup opening rejected");
        }

        const double seconds = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - start).count();
        std::cout << "LOOKUP_FILE_ACCEPT verify_s=" << seconds
                  << " transcript_digest=" << transcript.digest_hex()
                  << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cout << "LOOKUP_FILE_REJECT " << error.what() << '\n';
        return 2;
    }
}
